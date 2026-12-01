from django.urls import path

from accounts.views import (
    CsrfTokenView,
    LoginView,
    LogoutView,
    MeView,
    PreferencesView,
    RegisterView,
)

urlpatterns = [
    path("csrf/", CsrfTokenView.as_view(), name="auth-csrf"),
    path("register/", RegisterView.as_view(), name="auth-register"),
    path("login/", LoginView.as_view(), name="auth-login"),
    path("logout/", LogoutView.as_view(), name="auth-logout"),
    path("me/", MeView.as_view(), name="auth-me"),
    path("preferences/", PreferencesView.as_view(), name="auth-preferences"),
]
