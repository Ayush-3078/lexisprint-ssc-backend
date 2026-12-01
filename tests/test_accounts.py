import pytest
from django.db import IntegrityError
from rest_framework.test import APIClient

from accounts.models import User, UserPreference


@pytest.mark.django_db
class TestCustomUserModel:
    def test_create_user_normalizes_email(self):
        user = User.objects.create_user(
            email="  Aarav.SSC@Example.COM ",
            password="StrongPass!987",
            name="Aarav",
        )
        assert user.email == "aarav.ssc@example.com"
        assert hasattr(user, "preference")
        assert user.preference.daily_new_limit == 20

    def test_case_insensitive_email_uniqueness(self):
        User.objects.create_user(email="student@example.com", password="StrongPass!987")
        with pytest.raises(IntegrityError):
            User.objects.create(email="STUDENT@example.com", password="x")

    def test_create_superuser(self):
        admin_user = User.objects.create_superuser(
            email="Admin@Example.COM",
            password="SuperStrongPass!987",
        )
        assert admin_user.email == "admin@example.com"
        assert admin_user.is_staff is True
        assert admin_user.is_superuser is True
        assert UserPreference.objects.filter(user=admin_user).exists()


@pytest.mark.django_db
class TestAuthApi:
    def test_csrf_register_me_logout_login_flow(self):
        client = APIClient()

        csrf_resp = client.get("/api/auth/csrf/")
        assert csrf_resp.status_code == 200
        assert "csrftoken" in csrf_resp.cookies

        unauth_me = client.get("/api/auth/me/")
        assert unauth_me.status_code == 401
        assert "error" in unauth_me.json()

        reg_resp = client.post(
            "/api/auth/register/",
            {
                "email": "Aspirant@Example.COM",
                "password": "StrongSSC!Password9",
                "name": "Aspirant",
            },
            format="json",
        )
        assert reg_resp.status_code == 201
        reg_data = reg_resp.json()
        assert reg_data["user"]["email"] == "aspirant@example.com"
        assert reg_data["user"]["preferences"]["target_exam"] == "both"
        assert reg_data["streak"]["current"] == 0

        me_resp = client.get("/api/auth/me/")
        assert me_resp.status_code == 200
        assert me_resp.json()["user"]["email"] == "aspirant@example.com"

        logout_resp = client.post("/api/auth/logout/")
        assert logout_resp.status_code == 200
        assert client.get("/api/auth/me/").status_code == 401

        bad_login = client.post(
            "/api/auth/login/",
            {"email": "aspirant@example.com", "password": "WrongPassword123"},
            format="json",
        )
        assert bad_login.status_code == 401
        assert "error" in bad_login.json()

        good_login = client.post(
            "/api/auth/login/",
            {"email": "ASPIRANT@example.com", "password": "StrongSSC!Password9"},
            format="json",
        )
        assert good_login.status_code == 200
        assert good_login.json()["user"]["email"] == "aspirant@example.com"

    def test_duplicate_email_registration_rejected(self):
        User.objects.create_user(email="dup@example.com", password="StrongSSC!Password9")
        client = APIClient()
        resp = client.post(
            "/api/auth/register/",
            {"email": "DUP@example.com", "password": "StrongSSC!Password9"},
            format="json",
        )
        assert resp.status_code == 400
        body = resp.json()
        assert body["error"]["code"] == "validation_error"

    def test_csrf_enforced_with_session_client(self):
        User.objects.create_user(email="csrf@example.com", password="StrongSSC!Password9")
        client = APIClient(enforce_csrf_checks=True)

        csrf_resp = client.get("/api/auth/csrf/")
        assert csrf_resp.status_code == 200
        csrf_token = csrf_resp.cookies["csrftoken"].value

        # Missing X-CSRFToken header must be rejected with 403
        no_csrf = client.post(
            "/api/auth/login/",
            {"email": "csrf@example.com", "password": "StrongSSC!Password9"},
            format="json",
        )
        assert no_csrf.status_code == 403

        # Valid X-CSRFToken header succeeds
        with_csrf = client.post(
            "/api/auth/login/",
            {"email": "csrf@example.com", "password": "StrongSSC!Password9"},
            format="json",
            HTTP_X_CSRFTOKEN=csrf_token,
        )
        assert with_csrf.status_code == 200

        # Authenticated session mutation without X-CSRFToken must also return 403
        patch_no_csrf = client.patch(
            "/api/auth/preferences/",
            {"daily_new_limit": 25},
            format="json",
        )
        assert patch_no_csrf.status_code == 403

        # Authenticated session mutation WITH updated X-CSRFToken succeeds
        rotated_csrf = with_csrf.cookies["csrftoken"].value
        patch_with_csrf = client.patch(
            "/api/auth/preferences/",
            {"daily_new_limit": 25},
            format="json",
            HTTP_X_CSRFTOKEN=rotated_csrf,
        )
        assert patch_with_csrf.status_code == 200
        assert patch_with_csrf.json()["preferences"]["daily_new_limit"] == 25

    def test_login_throttled_after_limit(self):
        client = APIClient()
        for _ in range(10):
            resp = client.post(
                "/api/auth/login/",
                {"email": "nobody@example.com", "password": "WrongPassword123"},
                format="json",
            )
            assert resp.status_code == 401

        throttled = client.post(
            "/api/auth/login/",
            {"email": "nobody@example.com", "password": "WrongPassword123"},
            format="json",
        )
        assert throttled.status_code == 429
        assert "error" in throttled.json()


@pytest.mark.django_db
class TestPreferencesApi:
    def test_preferences_auth_validation_and_user_isolation(self):
        anon = APIClient()
        assert anon.get("/api/auth/preferences/").status_code == 401

        user_a = User.objects.create_user(email="a@example.com", password="StrongSSC!Password9")
        user_b = User.objects.create_user(email="b@example.com", password="StrongSSC!Password9")

        client_a = APIClient()
        client_a.force_authenticate(user=user_a)

        invalid_limit = client_a.patch(
            "/api/auth/preferences/",
            {"daily_new_limit": 2},
            format="json",
        )
        assert invalid_limit.status_code == 400
        assert invalid_limit.json()["error"]["code"] == "validation_error"

        invalid_ret = client_a.patch(
            "/api/auth/preferences/",
            {"desired_retention": 0.99},
            format="json",
        )
        assert invalid_ret.status_code == 400

        valid_resp = client_a.patch(
            "/api/auth/preferences/",
            {
                "target_exam": "tier2",
                "daily_new_limit": 35,
                "desired_retention": 0.92,
                "onboarding_completed": True,
            },
            format="json",
        )
        assert valid_resp.status_code == 200
        prefs = valid_resp.json()["preferences"]
        assert prefs["target_exam"] == "tier2"
        assert prefs["daily_new_limit"] == 35
        assert prefs["desired_retention"] == pytest.approx(0.92)
        assert prefs["onboarding_completed"] is True

        # User B's preferences remain completely untouched
        client_b = APIClient()
        client_b.force_authenticate(user=user_b)
        b_prefs = client_b.get("/api/auth/preferences/").json()["preferences"]
        assert b_prefs["target_exam"] == "both"
        assert b_prefs["daily_new_limit"] == 20
        assert b_prefs["onboarding_completed"] is False
