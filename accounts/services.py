from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
from datetime import timedelta
from typing import Any

from django.conf import settings
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError as DjangoValidationError
from django.db import transaction
from django.utils import timezone
from rest_framework.exceptions import AuthenticationFailed, Throttled, ValidationError

from accounts.email_sender import send_transactional_email
from accounts.email_templates import render_otp_email, render_welcome_email
from accounts.models import (
    DEFAULT_FOCUS_TRACKS,
    EmailVerificationOTP,
    LearnerProfile,
    TrustedDevice,
    User,
    UserPreference,
)

logger = logging.getLogger(__name__)

OTP_TTL_SECONDS = 600
OTP_RESEND_COOLDOWN_SECONDS = 20
OTP_VERIFY_TOKEN_TTL_SECONDS = 900
OTP_MAX_ATTEMPTS = 5
REMEMBER_ME_AGE_SECONDS = 90 * 24 * 60 * 60
TRUSTED_DEVICE_COOKIE_NAME = "lexi_device_token"
TRUSTED_DEVICE_HINT_COOKIE_NAME = "lexi_device_hint"
SESSION_REMEMBERED_KEY = "lexi_keep_signed_in"
_UNSET = object()
_DEVICE_REVOKED = object()


def _hash_otp(email: str, code: str) -> str:
    payload = f"{email}:{code}".encode("utf-8")
    key = settings.SECRET_KEY.encode("utf-8")
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


@transaction.atomic
def register_user(request, *, email: str, password: str, name: str = "") -> User:
    """Create a new user with normalized email, validate password, and start session."""
    normalized_email = User.objects.normalize_email(email)
    if User.objects.filter(email__iexact=normalized_email).exists():
        raise ValidationError({"email": ["An account with this email is already registered."]})

    clean_name = name.strip()
    candidate = User(email=normalized_email, name=clean_name, display_name=clean_name)
    try:
        validate_password(password, user=candidate)
    except DjangoValidationError as exc:
        raise ValidationError({"password": list(exc.messages)}) from exc

    user = User.objects.create_user(
        email=normalized_email,
        password=password,
        name=clean_name,
        display_name=clean_name,
    )
    UserPreference.objects.get_or_create(user=user)
    LearnerProfile.objects.get_or_create(
        user=user,
        defaults={"focus_tracks": list(DEFAULT_FOCUS_TRACKS)},
    )
    login(request, user)
    return user


@transaction.atomic
def request_registration_otp(
    *,
    email: str,
    first_name: str,
    last_name: str,
) -> dict[str, Any]:
    """Generate and deliver a 6-digit email verification code for new registration."""
    normalized_email = User.objects.normalize_email(email)
    if User.objects.filter(email__iexact=normalized_email).exists():
        raise ValidationError(
            {"email": ["An account with this email already exists. Try signing in instead."]}
        )

    clean_first = first_name.strip()
    clean_last = last_name.strip()
    if not clean_first:
        raise ValidationError({"first_name": ["First name is required."]})
    if not clean_last:
        raise ValidationError({"last_name": ["Surname is required."]})
    clean_name = f"{clean_first} {clean_last}".strip()

    now = timezone.now()
    latest = (
        EmailVerificationOTP.objects.filter(
            email=normalized_email,
            purpose="register",
            consumed_at__isnull=True,
        )
        .order_by("-created_at")
        .first()
    )
    if latest and latest.expires_at > now:
        elapsed = (now - latest.created_at).total_seconds()
        if elapsed < OTP_RESEND_COOLDOWN_SECONDS:
            wait = max(1, int(OTP_RESEND_COOLDOWN_SECONDS - elapsed))
            raise Throttled(
                wait=wait,
                detail=f"Please wait {wait} second(s) before requesting another verification code.",
            )

    code = f"{secrets.randbelow(1_000_000):06d}"

    # Invalidate older unconsumed codes for this email before issuing the fresh OTP
    EmailVerificationOTP.objects.filter(
        email=normalized_email,
        purpose="register",
        consumed_at__isnull=True,
    ).update(consumed_at=now)

    EmailVerificationOTP.objects.create(
        email=normalized_email,
        purpose="register",
        pending_first_name=clean_first,
        pending_last_name=clean_last,
        pending_name=clean_name,
        code_hash=_hash_otp(normalized_email, code),
        expires_at=now + timedelta(seconds=OTP_TTL_SECONDS),
    )

    subject, text_body, html_body = render_otp_email(
        code=code,
        recipient_email=normalized_email,
        name=clean_name,
        expires_minutes=OTP_TTL_SECONDS // 60,
    )
    delivery_mode = send_transactional_email(
        to_email=normalized_email,
        to_name=clean_name,
        subject=subject,
        text_content=text_body,
        html_content=html_body,
    )

    logger.info(
        "Issued registration OTP for %s (delivery=%s)",
        normalized_email,
        delivery_mode,
    )

    payload: dict[str, Any] = {
        "detail": (
            f"6-digit verification code sent via Brevo to {normalized_email}."
            if delivery_mode == "brevo"
            else f"6-digit verification code generated for {normalized_email}."
        ),
        "email": normalized_email,
        "expires_in_seconds": OTP_TTL_SECONDS,
        "resend_cooldown_seconds": OTP_RESEND_COOLDOWN_SECONDS,
        "delivery_mode": delivery_mode,
    }
    if settings.DEBUG and delivery_mode != "brevo":
        payload["dev_otp_preview"] = code
    return payload


@transaction.atomic
def verify_registration_otp(*, email: str, otp: str) -> dict[str, Any]:
    """Validate 6-digit OTP and issue a short-lived single-use verification token."""
    normalized_email = User.objects.normalize_email(email)
    now = timezone.now()
    record = (
        EmailVerificationOTP.objects.select_for_update()
        .filter(
            email=normalized_email,
            purpose="register",
            consumed_at__isnull=True,
        )
        .order_by("-created_at")
        .first()
    )
    if record is None or record.expires_at <= now:
        raise ValidationError(
            {"otp": ["Verification code has expired or was not found. Request a new code."]}
        )

    if record.attempts >= OTP_MAX_ATTEMPTS:
        raise ValidationError(
            {"otp": ["Too many incorrect attempts. Please request a fresh verification code."]}
        )

    expected_hash = _hash_otp(normalized_email, otp.strip())
    if not hmac.compare_digest(record.code_hash, expected_hash):
        record.attempts += 1
        record.save(update_fields=["attempts"])
        remaining = max(0, OTP_MAX_ATTEMPTS - record.attempts)
        raise ValidationError(
            {
                "otp": [
                    f"Incorrect verification code. {remaining} attempt(s) remaining."
                    if remaining > 0
                    else "Incorrect verification code. Request a new code to continue."
                ]
            }
        )

    token = secrets.token_urlsafe(32)
    record.verified_at = now
    record.verification_token = token
    record.save(update_fields=["verified_at", "verification_token"])

    return {
        "verified": True,
        "email": normalized_email,
        "verification_token": token,
    }


@transaction.atomic
def complete_otp_registration(
    *,
    email: str,
    verification_token: str,
    password: str,
    confirm_password: str,
    first_name: str = "",
    last_name: str = "",
    name: str = "",
) -> User:
    """Create verified account after OTP confirmation & password confirmation; requires login next."""
    normalized_email = User.objects.normalize_email(email)
    if password != confirm_password:
        raise ValidationError({"confirm_password": ["Passwords do not match."]})

    if User.objects.filter(email__iexact=normalized_email).exists():
        raise ValidationError(
            {"email": ["An account with this email is already registered."]}
        )

    now = timezone.now()
    record = (
        EmailVerificationOTP.objects.select_for_update()
        .filter(
            email=normalized_email,
            purpose="register",
            verification_token=verification_token,
            verified_at__isnull=False,
            consumed_at__isnull=True,
        )
        .order_by("-created_at")
        .first()
    )
    if record is None or (now - record.verified_at).total_seconds() > OTP_VERIFY_TOKEN_TTL_SECONDS:
        raise ValidationError(
            {
                "verification_token": [
                    "Email verification session expired. Please verify your email code again."
                ]
            }
        )

    clean_first = (first_name or record.pending_first_name or "").strip()
    clean_last = (last_name or record.pending_last_name or "").strip()
    clean_name = (name or f"{clean_first} {clean_last}".strip() or record.pending_name or "").strip()
    clean_display = clean_first or clean_name
    candidate = User(
        email=normalized_email,
        first_name=clean_first,
        last_name=clean_last,
        name=clean_name,
        display_name=clean_display,
    )
    try:
        validate_password(password, user=candidate)
    except DjangoValidationError as exc:
        raise ValidationError({"password": list(exc.messages)}) from exc

    user = User.objects.create_user(
        email=normalized_email,
        password=password,
        first_name=clean_first,
        last_name=clean_last,
        name=clean_name,
        display_name=clean_display,
        email_verified=True,
    )
    UserPreference.objects.get_or_create(user=user)
    LearnerProfile.objects.get_or_create(
        user=user,
        defaults={"focus_tracks": list(DEFAULT_FOCUS_TRACKS)},
    )

    record.consumed_at = now
    record.save(update_fields=["consumed_at"])

    # Send Midnight Ink & Saffron themed welcome email asynchronously/non-blockingly
    try:
        w_subject, w_text, w_html = render_welcome_email(
            name=clean_name,
            recipient_email=normalized_email,
        )
        send_transactional_email(
            to_email=normalized_email,
            to_name=clean_name,
            subject=w_subject,
            text_content=w_text,
            html_content=w_html,
        )
    except Exception:
        logger.warning("Welcome email delivery skipped/failed for %s", normalized_email)

    return user


def _hash_device_secret(selector: str, secret: str) -> str:
    payload = f"device:{selector}:{secret}".encode("utf-8")
    key = settings.SECRET_KEY.encode("utf-8")
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def _infer_device_label(request) -> str:
    if request is None:
        return "This device"
    ua = (request.META.get("HTTP_USER_AGENT") or "").lower()
    if not ua:
        return "This browser"
    browser = "Browser"
    if "edg/" in ua:
        browser = "Edge"
    elif "chrome/" in ua and "edg/" not in ua:
        browser = "Chrome"
    elif "firefox/" in ua:
        browser = "Firefox"
    elif "safari/" in ua and "chrome/" not in ua:
        browser = "Safari"

    os_name = "this device"
    if "iphone" in ua or "ipad" in ua:
        os_name = "iOS"
    elif "android" in ua:
        os_name = "Android"
    elif "windows" in ua:
        os_name = "Windows"
    elif "mac os" in ua or "macintosh" in ua:
        os_name = "Mac"
    elif "linux" in ua:
        os_name = "Linux"
    return f"{browser} on {os_name}"[:120]


def set_trusted_device_cookie(response, raw_token: str) -> None:
    response.set_cookie(
        TRUSTED_DEVICE_COOKIE_NAME,
        raw_token,
        max_age=REMEMBER_ME_AGE_SECONDS,
        httponly=True,
        samesite="Lax",
        secure=not settings.DEBUG,
        path="/",
    )
    response.set_cookie(
        TRUSTED_DEVICE_HINT_COOKIE_NAME,
        "1",
        max_age=REMEMBER_ME_AGE_SECONDS,
        httponly=False,
        samesite="Lax",
        secure=not settings.DEBUG,
        path="/",
    )


def clear_trusted_device_cookie(response) -> None:
    response.delete_cookie(TRUSTED_DEVICE_COOKIE_NAME, path="/", samesite="Lax")
    response.delete_cookie(TRUSTED_DEVICE_HINT_COOKIE_NAME, path="/", samesite="Lax")


def _session_set_remembered(request, remember_me: bool) -> None:
    session = getattr(request, "session", None)
    if session is None:
        return
    session.set_expiry(REMEMBER_ME_AGE_SECONDS if remember_me else 0)
    session[SESSION_REMEMBERED_KEY] = bool(remember_me)


def resolve_trusted_device_from_request(request) -> TrustedDevice | None:
    if request is None:
        return None
    raw = request.COOKIES.get(TRUSTED_DEVICE_COOKIE_NAME, "")
    if not raw or "." not in raw:
        return None
    selector, secret = raw.split(".", 1)
    if not selector or not secret:
        return None
    device = (
        TrustedDevice.objects.select_related("user")
        .filter(selector=selector, revoked_at__isnull=True)
        .first()
    )
    if device is None:
        return None
    if device.expires_at <= timezone.now() or not device.user.is_active:
        return None
    expected_hash = _hash_device_secret(selector, secret)
    if not hmac.compare_digest(device.token_hash, expected_hash):
        return None
    return device


def _issue_or_rotate_trusted_device(
    request,
    user: User,
    *,
    auto_sign_in: bool,
    quick_sign_in: bool,
) -> tuple[TrustedDevice, str]:
    now = timezone.now()
    expires_at = now + timedelta(seconds=REMEMBER_ME_AGE_SECONDS)
    existing = resolve_trusted_device_from_request(request)
    secret = secrets.token_urlsafe(32)
    label = _infer_device_label(request)

    if existing is not None and existing.user_id == user.id:
        existing.token_hash = _hash_device_secret(existing.selector, secret)
        existing.auto_sign_in = auto_sign_in
        existing.quick_sign_in = quick_sign_in
        existing.last_used_at = now
        existing.expires_at = expires_at
        if not existing.device_label or existing.device_label in {"This browser", "This device"}:
            existing.device_label = label
        existing.save(
            update_fields=[
                "token_hash",
                "auto_sign_in",
                "quick_sign_in",
                "last_used_at",
                "expires_at",
                "device_label",
            ]
        )
        if request is not None:
            request._active_trusted_device = existing
        return existing, f"{existing.selector}.{secret}"

    if existing is not None and existing.user_id != user.id:
        existing.revoked_at = now
        existing.auto_sign_in = False
        existing.quick_sign_in = False
        existing.save(update_fields=["revoked_at", "auto_sign_in", "quick_sign_in"])

    selector = secrets.token_hex(12)
    device = TrustedDevice.objects.create(
        user=user,
        selector=selector,
        token_hash=_hash_device_secret(selector, secret),
        device_label=label,
        auto_sign_in=auto_sign_in,
        quick_sign_in=quick_sign_in,
        last_used_at=now,
        expires_at=expires_at,
    )
    if request is not None:
        request._active_trusted_device = device
    return device, f"{selector}.{secret}"


def _rotate_trusted_device(
    device: TrustedDevice,
    request,
    *,
    auto_sign_in: bool | None = None,
    quick_sign_in: bool | None = None,
) -> str:
    now = timezone.now()
    secret = secrets.token_urlsafe(32)
    device.token_hash = _hash_device_secret(device.selector, secret)
    device.last_used_at = now
    device.expires_at = now + timedelta(seconds=REMEMBER_ME_AGE_SECONDS)
    if auto_sign_in is not None:
        device.auto_sign_in = auto_sign_in
    if quick_sign_in is not None:
        device.quick_sign_in = quick_sign_in
    if not device.device_label:
        device.device_label = _infer_device_label(request)
    device.save(
        update_fields=[
            "token_hash",
            "last_used_at",
            "expires_at",
            "auto_sign_in",
            "quick_sign_in",
            "device_label",
        ]
    )
    if request is not None:
        request._active_trusted_device = device
    return f"{device.selector}.{secret}"


def login_user(
    request,
    *,
    email: str,
    password: str,
    remember_me: bool = True,
    save_member_details: bool | None = None,
) -> tuple[User, str | None, bool]:
    """Authenticate credentials against normalized email and establish session."""
    normalized_email = User.objects.normalize_email(email)
    user = authenticate(request, email=normalized_email, password=password)
    if user is None:
        raise AuthenticationFailed("Invalid email or password.")
    if not user.is_active:
        raise AuthenticationFailed("This account is inactive.")
    login(request, user)
    _session_set_remembered(request, bool(remember_me))

    if remember_me:
        _, raw_token = _issue_or_rotate_trusted_device(
            request, user, auto_sign_in=True, quick_sign_in=True
        )
        return user, raw_token, False

    if save_member_details is True:
        _, raw_token = _issue_or_rotate_trusted_device(
            request, user, auto_sign_in=False, quick_sign_in=True
        )
        return user, raw_token, False

    existing = resolve_trusted_device_from_request(request)
    if existing is not None and existing.user_id == user.id:
        existing.revoked_at = timezone.now()
        existing.auto_sign_in = False
        existing.quick_sign_in = False
        existing.save(update_fields=["revoked_at", "auto_sign_in", "quick_sign_in"])
        if request is not None:
            request._active_trusted_device = _DEVICE_REVOKED
        return user, None, True

    return user, None, bool(request.COOKIES.get(TRUSTED_DEVICE_COOKIE_NAME) and existing is None)


def logout_user(request, *, forget_device: bool = False) -> bool:
    """End the current Django session; preserve saved quick sign-in unless forget_device=True."""
    device = resolve_trusted_device_from_request(request)
    has_cookie = bool(request.COOKIES.get(TRUSTED_DEVICE_COOKIE_NAME))
    logout(request)

    if device is None:
        return has_cookie

    if forget_device or not device.quick_sign_in:
        device.revoked_at = timezone.now()
        device.auto_sign_in = False
        device.quick_sign_in = False
        device.save(update_fields=["revoked_at", "auto_sign_in", "quick_sign_in"])
        return True

    if device.auto_sign_in:
        device.auto_sign_in = False
        device.save(update_fields=["auto_sign_in"])
    return False


def device_status_for_request(request) -> dict[str, Any]:
    """Return non-sensitive saved-member summary for the browser's trusted device cookie."""
    device = resolve_trusted_device_from_request(request)
    has_cookie = bool(request.COOKIES.get(TRUSTED_DEVICE_COOKIE_NAME))
    if device is None or not device.quick_sign_in:
        return {"recognized": False, "stale_cookie": has_cookie}

    user = device.user
    return {
        "recognized": True,
        "stale_cookie": False,
        "member": {
            "email": user.email,
            "first_name": user.first_name,
            "last_name": user.last_name,
            "name": user.name,
            "display_name": user.get_display_name(),
            "email_verified": user.email_verified,
            "device_label": device.device_label or _infer_device_label(request),
            "auto_sign_in": device.auto_sign_in,
            "last_used_at": device.last_used_at.isoformat(),
        },
    }


def login_via_trusted_device(request, *, keep_signed_in: bool = True) -> tuple[User, str]:
    """Sign a recognized member in using their HttpOnly rotated TrustedDevice token."""
    device = resolve_trusted_device_from_request(request)
    if device is None or not device.quick_sign_in:
        raise AuthenticationFailed("Saved details expired. Please sign in with your password.")
    user = device.user
    backend = (getattr(settings, "AUTHENTICATION_BACKENDS", None) or ["django.contrib.auth.backends.ModelBackend"])[0]
    login(request, user, backend=backend)
    _session_set_remembered(request, bool(keep_signed_in))
    raw_token = _rotate_trusted_device(
        device,
        request,
        auto_sign_in=bool(keep_signed_in),
        quick_sign_in=True,
    )
    return user, raw_token


def resume_session_from_trusted_device(request) -> tuple[User, str] | None:
    """Silently restore an expired Django session when auto_sign_in is enabled on this device."""
    device = resolve_trusted_device_from_request(request)
    if device is None or not device.auto_sign_in:
        return None
    user = device.user
    backend = (getattr(settings, "AUTHENTICATION_BACKENDS", None) or ["django.contrib.auth.backends.ModelBackend"])[0]
    login(request, user, backend=backend)
    _session_set_remembered(request, True)
    raw_token = _rotate_trusted_device(device, request, auto_sign_in=True, quick_sign_in=True)
    return user, raw_token


def set_device_persistence(
    request,
    user: User,
    *,
    keep_signed_in: bool,
    save_member_details: bool = True,
) -> tuple[str | None, bool]:
    """Apply user's 'Keep me signed in on this device?' choice for the current session."""
    _session_set_remembered(request, bool(keep_signed_in))
    if keep_signed_in or save_member_details:
        _, raw_token = _issue_or_rotate_trusted_device(
            request,
            user,
            auto_sign_in=bool(keep_signed_in),
            quick_sign_in=bool(save_member_details or keep_signed_in),
        )
        return raw_token, False

    existing = resolve_trusted_device_from_request(request)
    if existing is not None and existing.user_id == user.id:
        existing.revoked_at = timezone.now()
        existing.auto_sign_in = False
        existing.quick_sign_in = False
        existing.save(update_fields=["revoked_at", "auto_sign_in", "quick_sign_in"])
        if request is not None:
            request._active_trusted_device = _DEVICE_REVOKED
        return None, True
    return None, bool(request.COOKIES.get(TRUSTED_DEVICE_COOKIE_NAME))


def forget_trusted_device(request) -> None:
    """Revoke saved device token for the current browser and downgrade session to temporary."""
    device = resolve_trusted_device_from_request(request)
    if device is not None:
        device.revoked_at = timezone.now()
        device.auto_sign_in = False
        device.quick_sign_in = False
        device.save(update_fields=["revoked_at", "auto_sign_in", "quick_sign_in"])
    if request is not None:
        request._active_trusted_device = _DEVICE_REVOKED
    user = getattr(request, "user", None)
    if user is not None and user.is_authenticated:
        _session_set_remembered(request, False)


def get_device_session_info(request, user: User) -> dict[str, Any]:
    cached = getattr(request, "_active_trusted_device", _UNSET) if request is not None else _UNSET
    if cached is _DEVICE_REVOKED:
        device = None
    elif cached is not _UNSET:
        device = cached
    else:
        device = resolve_trusted_device_from_request(request)
    device_matches = device is not None and device.user_id == user.id
    session = getattr(request, "session", None)
    session_remembered = bool(session.get(SESSION_REMEMBERED_KEY, False)) if session is not None else False
    return {
        "is_device_remembered": bool((device_matches and device.auto_sign_in) or session_remembered),
        "quick_sign_in_saved": bool(device_matches and device.quick_sign_in),
        "device_label": (
            device.device_label
            if device_matches and device.device_label
            else _infer_device_label(request)
        ),
    }


def update_user_preferences(user: User, validated_data: dict[str, Any]) -> UserPreference:
    """Update only the authenticated user's own preference fields."""
    pref, _ = UserPreference.objects.get_or_create(user=user)
    for field, value in validated_data.items():
        setattr(pref, field, value)
    pref.save()
    return pref


@transaction.atomic
def update_learner_profile(user: User, validated_data: dict[str, Any]) -> tuple[User, LearnerProfile]:
    """Update authenticated user's display/name fields and LearnerProfile attributes."""
    profile, _ = LearnerProfile.objects.get_or_create(
        user=user,
        defaults={"focus_tracks": list(DEFAULT_FOCUS_TRACKS)},
    )

    user_fields_changed: list[str] = []
    if "first_name" in validated_data:
        user.first_name = validated_data["first_name"].strip()
        user_fields_changed.append("first_name")
    if "last_name" in validated_data:
        user.last_name = validated_data["last_name"].strip()
        user_fields_changed.append("last_name")
    if "name" in validated_data:
        user.name = validated_data["name"].strip()
        user_fields_changed.append("name")
    elif "first_name" in validated_data or "last_name" in validated_data:
        combined = f"{user.first_name} {user.last_name}".strip()
        if combined:
            user.name = combined
            user_fields_changed.append("name")
    if "display_name" in validated_data:
        user.display_name = validated_data["display_name"].strip()
        user_fields_changed.append("display_name")
        if "name" not in validated_data and user.display_name and not user.name:
            user.name = user.display_name
            user_fields_changed.append("name")
    if user_fields_changed:
        user.save(update_fields=list(dict.fromkeys(user_fields_changed)))

    profile_fields = {
        "learning_reason",
        "current_level",
        "focus_tracks",
        "known_topics_note",
        "learning_goals_note",
        "weekly_study_days",
        "daily_minutes_goal",
    }
    for field in profile_fields:
        if field in validated_data:
            val = validated_data[field]
            if isinstance(val, str) and field in {"known_topics_note", "learning_goals_note"}:
                val = val.strip()
            setattr(profile, field, val)
    profile.save()
    return user, profile
