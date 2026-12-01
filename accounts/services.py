from __future__ import annotations

from typing import Any

from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError as DjangoValidationError
from django.db import transaction
from rest_framework.exceptions import AuthenticationFailed, ValidationError

from accounts.models import User, UserPreference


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
    login(request, user)
    return user


def login_user(request, *, email: str, password: str) -> User:
    """Authenticate credentials against normalized email and establish session."""
    normalized_email = User.objects.normalize_email(email)
    user = authenticate(request, email=normalized_email, password=password)
    if user is None:
        raise AuthenticationFailed("Invalid email or password.")
    if not user.is_active:
        raise AuthenticationFailed("This account is inactive.")
    login(request, user)
    return user


def logout_user(request) -> None:
    """End the current authenticated Django session."""
    logout(request)


def update_user_preferences(user: User, validated_data: dict[str, Any]) -> UserPreference:
    """Update only the authenticated user's own preference fields."""
    pref, _ = UserPreference.objects.get_or_create(user=user)
    for field, value in validated_data.items():
        setattr(pref, field, value)
    pref.save()
    return pref
