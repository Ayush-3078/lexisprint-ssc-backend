from django.utils.decorators import method_decorator
from django.views.decorators.csrf import csrf_protect, ensure_csrf_cookie
from rest_framework import status
from rest_framework.exceptions import NotAuthenticated
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView

from accounts.models import DEFAULT_FOCUS_TRACKS, LearnerProfile, UserPreference
from accounts.serializers import (
    CompleteOTPRegisterSerializer,
    DeviceLoginSerializer,
    DeviceRememberSerializer,
    LearnerProfileSerializer,
    LoginSerializer,
    LogoutSerializer,
    ProfileUpdateSerializer,
    RegisterSerializer,
    RequestOTPSerializer,
    UserPreferenceSerializer,
    UserProfileSerializer,
    VerifyOTPSerializer,
)
from accounts.services import (
    clear_trusted_device_cookie,
    complete_otp_registration,
    device_status_for_request,
    forget_trusted_device,
    get_device_session_info,
    login_user,
    login_via_trusted_device,
    logout_user,
    register_user,
    request_registration_otp,
    resume_session_from_trusted_device,
    set_device_persistence,
    set_trusted_device_cookie,
    update_learner_profile,
    update_user_preferences,
    verify_registration_otp,
)


def _user_payload(user, request=None) -> dict:
    UserPreference.objects.get_or_create(user=user)
    LearnerProfile.objects.get_or_create(
        user=user,
        defaults={"focus_tracks": list(DEFAULT_FOCUS_TRACKS)},
    )
    payload = {
        "user": UserProfileSerializer(user).data,
        "streak": {
            "current": user.current_streak,
            "longest": user.longest_streak,
            "last_study_date": user.last_study_date,
            "freezes": user.streak_freezes,
            "freeze_used_on": user.streak_freeze_used_on,
        },
    }
    if request is not None:
        payload["device_session"] = get_device_session_info(request, user)
    return payload


@method_decorator(ensure_csrf_cookie, name="dispatch")
class CsrfTokenView(APIView):
    """Set csrftoken cookie for browser SPA requests."""

    authentication_classes = []
    permission_classes = [AllowAny]

    def get(self, request: Request) -> Response:
        return Response({"detail": "CSRF cookie set"}, status=status.HTTP_200_OK)


@method_decorator(csrf_protect, name="dispatch")
class RegisterView(APIView):
    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "auth_rate"

    def post(self, request: Request) -> Response:
        serializer = RegisterSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        user = register_user(request, **serializer.validated_data)
        return Response(_user_payload(user, request=request), status=status.HTTP_201_CREATED)


@method_decorator(csrf_protect, name="dispatch")
class RegisterRequestOTPView(APIView):
    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "otp_rate"

    def post(self, request: Request) -> Response:
        serializer = RequestOTPSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        payload = request_registration_otp(**serializer.validated_data)
        return Response(payload, status=status.HTTP_200_OK)


@method_decorator(csrf_protect, name="dispatch")
class RegisterVerifyOTPView(APIView):
    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "otp_rate"

    def post(self, request: Request) -> Response:
        serializer = VerifyOTPSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        payload = verify_registration_otp(**serializer.validated_data)
        return Response(payload, status=status.HTTP_200_OK)


@method_decorator(csrf_protect, name="dispatch")
class RegisterCompleteOTPView(APIView):
    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "otp_rate"

    def post(self, request: Request) -> Response:
        serializer = CompleteOTPRegisterSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        user = complete_otp_registration(**serializer.validated_data)
        return Response(
            {
                "created": True,
                "email": user.email,
                "email_verified": user.email_verified,
                "message": "Your email is verified and your account is ready. Please sign in.",
            },
            status=status.HTTP_201_CREATED,
        )


@method_decorator(csrf_protect, name="dispatch")
class LoginView(APIView):
    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "auth_rate"

    def post(self, request: Request) -> Response:
        serializer = LoginSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        user, raw_token, clear_cookie = login_user(request, **serializer.validated_data)
        response = Response(_user_payload(user, request=request), status=status.HTTP_200_OK)
        if raw_token:
            set_trusted_device_cookie(response, raw_token)
        elif clear_cookie:
            clear_trusted_device_cookie(response)
        return response


@method_decorator(csrf_protect, name="dispatch")
class LogoutView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        serializer = LogoutSerializer(data=request.data or {})
        serializer.is_valid(raise_exception=True)
        clear_cookie = logout_user(
            request,
            forget_device=serializer.validated_data["forget_device"],
        )
        response = Response({"ok": True}, status=status.HTTP_200_OK)
        if clear_cookie:
            clear_trusted_device_cookie(response)
        return response


class MeView(APIView):
    permission_classes = [AllowAny]

    def get(self, request: Request) -> Response:
        if request.user and request.user.is_authenticated:
            return Response(_user_payload(request.user, request=request), status=status.HTTP_200_OK)

        resumed = resume_session_from_trusted_device(request)
        if resumed is not None:
            user, raw_token = resumed
            response = Response(_user_payload(user, request=request), status=status.HTTP_200_OK)
            set_trusted_device_cookie(response, raw_token)
            return response

        raise NotAuthenticated()


class DeviceStatusView(APIView):
    permission_classes = [AllowAny]

    def get(self, request: Request) -> Response:
        info = device_status_for_request(request)
        stale_cookie = info.pop("stale_cookie", False)
        response = Response(info, status=status.HTTP_200_OK)
        if stale_cookie:
            clear_trusted_device_cookie(response)
        return response


@method_decorator(csrf_protect, name="dispatch")
class DeviceLoginView(APIView):
    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "auth_rate"

    def post(self, request: Request) -> Response:
        serializer = DeviceLoginSerializer(data=request.data or {})
        serializer.is_valid(raise_exception=True)
        user, raw_token = login_via_trusted_device(
            request,
            keep_signed_in=serializer.validated_data["keep_signed_in"],
        )
        response = Response(_user_payload(user, request=request), status=status.HTTP_200_OK)
        set_trusted_device_cookie(response, raw_token)
        return response


@method_decorator(csrf_protect, name="dispatch")
class DeviceRememberView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        serializer = DeviceRememberSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        raw_token, clear_cookie = set_device_persistence(
            request,
            request.user,
            keep_signed_in=serializer.validated_data["keep_signed_in"],
            save_member_details=serializer.validated_data["save_member_details"],
        )
        response = Response(
            {"ok": True, "device_session": get_device_session_info(request, request.user)},
            status=status.HTTP_200_OK,
        )
        if raw_token:
            set_trusted_device_cookie(response, raw_token)
        elif clear_cookie:
            clear_trusted_device_cookie(response)
        return response


@method_decorator(csrf_protect, name="dispatch")
class DeviceForgetView(APIView):
    permission_classes = [AllowAny]

    def post(self, request: Request) -> Response:
        forget_trusted_device(request)
        response = Response({"ok": True, "recognized": False}, status=status.HTTP_200_OK)
        clear_trusted_device_cookie(response)
        return response


class PreferencesView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        pref, _ = UserPreference.objects.get_or_create(user=request.user)
        return Response({"preferences": UserPreferenceSerializer(pref).data})

    def patch(self, request: Request) -> Response:
        pref, _ = UserPreference.objects.get_or_create(user=request.user)
        serializer = UserPreferenceSerializer(pref, data=request.data, partial=True)
        serializer.is_valid(raise_exception=True)
        updated = update_user_preferences(request.user, serializer.validated_data)
        return Response({"preferences": UserPreferenceSerializer(updated).data})


class ProfileView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        payload = _user_payload(request.user, request=request)
        prof = request.user.learner_profile
        payload["profile"] = LearnerProfileSerializer(prof).data
        return Response(payload, status=status.HTTP_200_OK)

    def patch(self, request: Request) -> Response:
        serializer = ProfileUpdateSerializer(data=request.data, partial=True)
        serializer.is_valid(raise_exception=True)
        user, prof = update_learner_profile(request.user, serializer.validated_data)
        payload = _user_payload(user, request=request)
        payload["profile"] = LearnerProfileSerializer(prof).data
        return Response(payload, status=status.HTTP_200_OK)
