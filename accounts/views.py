from django.utils.decorators import method_decorator
from django.views.decorators.csrf import csrf_protect, ensure_csrf_cookie
from rest_framework import status
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView

from accounts.models import UserPreference
from accounts.serializers import (
    LoginSerializer,
    RegisterSerializer,
    UserPreferenceSerializer,
    UserProfileSerializer,
)
from accounts.services import (
    login_user,
    logout_user,
    register_user,
    update_user_preferences,
)


def _user_payload(user) -> dict:
    UserPreference.objects.get_or_create(user=user)
    return {
        "user": UserProfileSerializer(user).data,
        "streak": {
            "current": user.current_streak,
            "longest": user.longest_streak,
            "last_study_date": user.last_study_date,
            "freezes": user.streak_freezes,
            "freeze_used_on": user.streak_freeze_used_on,
        },
    }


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
        return Response(_user_payload(user), status=status.HTTP_201_CREATED)


@method_decorator(csrf_protect, name="dispatch")
class LoginView(APIView):
    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "auth_rate"

    def post(self, request: Request) -> Response:
        serializer = LoginSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        user = login_user(request, **serializer.validated_data)
        return Response(_user_payload(user), status=status.HTTP_200_OK)


class LogoutView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        logout_user(request)
        return Response({"ok": True}, status=status.HTTP_200_OK)


class MeView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        return Response(_user_payload(request.user), status=status.HTTP_200_OK)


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
