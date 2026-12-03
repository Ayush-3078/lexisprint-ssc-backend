from django.urls import path

from accounts.views import (
    CsrfTokenView,
    DeviceForgetView,
    DeviceLoginView,
    DeviceRememberView,
    DeviceStatusView,
    LoginView,
    LogoutView,
    MeView,
    PreferencesView,
    ProfileView,
    RegisterCompleteOTPView,
    RegisterRequestOTPView,
    RegisterVerifyOTPView,
    RegisterView,
)

urlpatterns = [
    path("csrf/", CsrfTokenView.as_view(), name="auth-csrf"),
    path("register/", RegisterView.as_view(), name="auth-register"),
    path("register/request-otp/", RegisterRequestOTPView.as_view(), name="auth-register-request-otp"),
    path("register/verify-otp/", RegisterVerifyOTPView.as_view(), name="auth-register-verify-otp"),
    path("register/complete/", RegisterCompleteOTPView.as_view(), name="auth-register-complete"),
    path("login/", LoginView.as_view(), name="auth-login"),
    path("logout/", LogoutView.as_view(), name="auth-logout"),
    path("me/", MeView.as_view(), name="auth-me"),
    path("device/", DeviceStatusView.as_view(), name="auth-device-status"),
    path("device/login/", DeviceLoginView.as_view(), name="auth-device-login"),
    path("device/remember/", DeviceRememberView.as_view(), name="auth-device-remember"),
    path("device/forget/", DeviceForgetView.as_view(), name="auth-device-forget"),
    path("preferences/", PreferencesView.as_view(), name="auth-preferences"),
    path("profile/", ProfileView.as_view(), name="auth-profile"),
]
