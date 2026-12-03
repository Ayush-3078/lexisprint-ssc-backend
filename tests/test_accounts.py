import json
import re
from unittest.mock import MagicMock, patch

import pytest
from django.core import mail
from django.db import IntegrityError
from rest_framework.test import APIClient

from accounts.email_templates import render_otp_email
from accounts.models import LearnerProfile, TrustedDevice, User, UserPreference
from practice.services.selector import build_practice_home, generate_practice_batch
from study.services.fsrs_service import build_queue
from vocab.models import VocabItem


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


@pytest.mark.django_db
class TestEmailOtpAndLearnerProfile:
    def test_otp_signup_verify_password_confirm_then_login(self, settings):
        settings.DEBUG = True
        settings.BREVO_CONFIGURED = False
        mail.outbox.clear()
        client = APIClient()

        req_resp = client.post(
            "/api/auth/register/request-otp/",
            {
                "email": "  NewLearner@Example.COM ",
                "first_name": "Riya",
                "last_name": "Sharma",
            },
            format="json",
        )
        assert req_resp.status_code == 200
        req_data = req_resp.json()
        assert req_data["email"] == "newlearner@example.com"
        assert req_data["delivery_mode"] == "dev_console"
        assert len(mail.outbox) == 1
        match = re.search(r"\b(\d{6})\b", mail.outbox[0].body)
        assert match is not None
        code = match.group(1)
        # Verify HTML alternative uses Midnight Ink & Saffron theme
        assert len(mail.outbox[0].alternatives) == 1
        html_alt, mime = mail.outbox[0].alternatives[0]
        assert mime == "text/html"
        assert "#0B0F1A" in html_alt and "#FFB020" in html_alt

        # Wrong OTP fails
        bad_verify = client.post(
            "/api/auth/register/verify-otp/",
            {"email": "newlearner@example.com", "otp": "000000" if code != "000000" else "999999"},
            format="json",
        )
        assert bad_verify.status_code == 400

        # Valid 6-digit OTP yields verification_token
        good_verify = client.post(
            "/api/auth/register/verify-otp/",
            {"email": "newlearner@example.com", "otp": code},
            format="json",
        )
        assert good_verify.status_code == 200
        token = good_verify.json()["verification_token"]
        assert token

        # Mismatched confirm_password rejected
        mismatch = client.post(
            "/api/auth/register/complete/",
            {
                "email": "newlearner@example.com",
                "verification_token": token,
                "password": "StrongSSC!Password9",
                "confirm_password": "DifferentPassword9!",
            },
            format="json",
        )
        assert mismatch.status_code == 400

        # Matching passwords create verified account without auto-logging in
        done = client.post(
            "/api/auth/register/complete/",
            {
                "email": "newlearner@example.com",
                "verification_token": token,
                "password": "StrongSSC!Password9",
                "confirm_password": "StrongSSC!Password9",
                "first_name": "Riya",
                "last_name": "Sharma",
            },
            format="json",
        )
        assert done.status_code == 201
        assert done.json()["email_verified"] is True
        assert client.get("/api/auth/me/").status_code == 401

        # User signs in with newly created credentials
        login_resp = client.post(
            "/api/auth/login/",
            {
                "email": "newlearner@example.com",
                "password": "StrongSSC!Password9",
                "remember_me": False,
            },
            format="json",
        )
        assert login_resp.status_code == 200
        me = login_resp.json()["user"]
        assert me["email_verified"] is True
        assert me["first_name"] == "Riya"
        assert me["last_name"] == "Sharma"
        assert me["display_name"] == "Riya"
        assert me["profile"]["learning_reason"] == "ssc_cgl"
        assert len(me["profile"]["focus_tracks"]) == 4

    def test_profile_update_and_focus_track_weighting(self):
        user = User.objects.create_user(
            email="focus@example.com",
            password="StrongSSC!Password9",
            email_verified=True,
        )
        client = APIClient()
        client.force_authenticate(user=user)

        patch_resp = client.patch(
            "/api/auth/profile/",
            {
                "display_name": "Kabir",
                "learning_reason": "daily_fluency",
                "current_level": "intermediate",
                "focus_tracks": ["idioms"],
                "known_topics_note": "Basic adjectives and common verbs",
                "learning_goals_note": "Speak naturally with idiomatic expressions",
                "weekly_study_days": 6,
                "daily_minutes_goal": 20,
            },
            format="json",
        )
        assert patch_resp.status_code == 200
        prof = patch_resp.json()["profile"]
        assert prof["learning_reason"] == "daily_fluency"
        assert prof["current_level"] == "intermediate"
        assert prof["focus_tracks"] == ["idioms"]
        assert prof["weekly_study_days"] == 6
        assert patch_resp.json()["user"]["display_name"] == "Kabir"

        # Seed minimal pools across all 4 tracks
        for i in range(6):
            VocabItem.objects.create(
                item_type=VocabItem.ItemType.SYNONYM,
                headword=f"SynFocus{i}",
                slug=f"syn-focus-{i}",
                meaning=f"Syn meaning {i}",
                synonyms=[f"Alike{i}", f"Twin{i}"],
                antonyms=[f"Diff{i}"],
                difficulty=2,
            )
            VocabItem.objects.create(
                item_type=VocabItem.ItemType.ANTONYM,
                headword=f"AntFocus{i}",
                slug=f"ant-focus-{i}",
                meaning=f"Ant meaning {i}",
                synonyms=[f"Same{i}"],
                antonyms=[f"Opposite{i}"],
                difficulty=2,
            )
            VocabItem.objects.create(
                item_type=VocabItem.ItemType.OWS,
                headword=f"OwsFocus{i}",
                slug=f"ows-focus-{i}",
                meaning=f"One who does task {i}",
                difficulty=2,
            )
            VocabItem.objects.create(
                item_type=VocabItem.ItemType.IDIOM,
                headword=f"Break ice {i}",
                slug=f"idiom-focus-{i}",
                meaning=f"Idiom meaning {i}",
                difficulty=2,
            )

        batch = generate_practice_batch(user=user, track="daily", count=10, seed=42)
        idiom_count = sum(1 for q in batch if q.track == "idioms")
        assert idiom_count >= 4  # extra focus load places >= 40-50% on chosen single focus track

        home = build_practice_home(user)
        assert home["focus_tracks"] == ["idioms"]
        assert home["learning_reason"] == "daily_fluency"
        assert home["overall_progress"]["total_items"] > 0
        assert home["overall_progress"]["remaining_to_master"] == home["overall_progress"]["total_items"]
        idiom_track = next(t for t in home["tracks"] if t["track"] == "idioms")
        assert idiom_track["is_focus"] is True

        queue = build_queue(user, limit=6)
        focus_cards = [c for c in queue.cards if c.item.item_type == VocabItem.ItemType.IDIOM]
        assert len(focus_cards) >= 3

    def test_brevo_http_api_delivery_uses_themed_template_and_hides_dev_preview(self, settings):
        settings.DEBUG = True
        settings.BREVO_API_KEY = "xkeysib-test-only"
        settings.BREVO_SENDER_EMAIL = "hello@lexisprint.local"
        settings.BREVO_SENDER_NAME = "LexiSprint"
        settings.BREVO_API_URL = "https://api.brevo.com/v3/smtp/email"
        settings.BREVO_CONFIGURED = True

        # HTML escaping check on user-supplied name
        _, _, escaped_html = render_otp_email(
            code="123456",
            recipient_email="safe@example.com",
            name="<script>alert(1)</script>",
        )
        assert "<script>" not in escaped_html
        assert "&lt;script&gt;" in escaped_html

        captured: dict[str, object] = {}
        fake_resp = MagicMock()
        fake_resp.status = 201
        fake_ctx = MagicMock()
        fake_ctx.__enter__.return_value = fake_resp
        fake_ctx.__exit__.return_value = False

        def fake_urlopen(req, timeout=10):
            captured["url"] = req.full_url
            captured["headers"] = dict(req.header_items())
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return fake_ctx

        client = APIClient()
        with patch("accounts.email_sender.urllib.request.urlopen", side_effect=fake_urlopen):
            resp = client.post(
                "/api/auth/register/request-otp/",
                {
                    "email": "brevo_user@example.com",
                    "first_name": "Ananya",
                    "last_name": "Verma",
                },
                format="json",
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["delivery_mode"] == "brevo"
        assert "dev_otp_preview" not in data
        assert captured["url"] == "https://api.brevo.com/v3/smtp/email"
        headers_lower = {k.lower(): v for k, v in captured["headers"].items()}
        assert headers_lower["api-key"] == "xkeysib-test-only"
        sent_body = captured["body"]
        assert sent_body["sender"] == {"name": "LexiSprint", "email": "hello@lexisprint.local"}
        assert sent_body["to"] == [{"email": "brevo_user@example.com", "name": "Ananya Verma"}]
        assert "#0B0F1A" in sent_body["htmlContent"]
        assert "#FFB020" in sent_body["htmlContent"]
        assert "#FBF7F0" in sent_body["htmlContent"]


@pytest.mark.django_db
class TestTrustedDevicePersistence:
    def test_keep_signed_in_auto_resumes_and_rotates_token(self):
        user = User.objects.create_user(
            email="saved@example.com",
            password="StrongSSC!Password9",
            first_name="Aarav",
            last_name="Patel",
            name="Aarav Patel",
            display_name="Aarav",
            email_verified=True,
        )
        client = APIClient()

        login_resp = client.post(
            "/api/auth/login/",
            {"email": "saved@example.com", "password": "StrongSSC!Password9", "remember_me": True},
            format="json",
        )
        assert login_resp.status_code == 200
        assert login_resp.json()["device_session"]["is_device_remembered"] is True
        assert login_resp.json()["device_session"]["quick_sign_in_saved"] is True

        raw_cookie = login_resp.cookies["lexi_device_token"].value
        assert login_resp.cookies["lexi_device_token"]["httponly"] is True
        assert login_resp.cookies["lexi_device_hint"].value == "1"

        device = TrustedDevice.objects.get(user=user)
        assert device.auto_sign_in is True
        assert device.quick_sign_in is True
        assert raw_cookie.split(".", 1)[1] not in device.token_hash

        # Simulate browser restart where ephemeral sessionid is lost, keeping lexi_device_token
        client.cookies.pop("sessionid", None)
        resumed_me = client.get("/api/auth/me/")
        assert resumed_me.status_code == 200
        assert resumed_me.json()["user"]["email"] == "saved@example.com"
        rotated_cookie = resumed_me.cookies["lexi_device_token"].value
        assert rotated_cookie != raw_cookie

        # Old token must no longer authenticate after rotation
        stale_client = APIClient()
        stale_client.cookies["lexi_device_token"] = raw_cookie
        assert stale_client.get("/api/auth/me/").status_code == 401
        assert stale_client.get("/api/auth/device/").json() == {"recognized": False}

    def test_logout_preserves_saved_member_for_one_click_signin_and_forget_revokes(self):
        user = User.objects.create_user(
            email="member@example.com",
            password="StrongSSC!Password9",
            first_name="Riya",
            last_name="Sharma",
            name="Riya Sharma",
            display_name="Riya",
            email_verified=True,
        )
        client = APIClient()
        client.post(
            "/api/auth/login/",
            {"email": "member@example.com", "password": "StrongSSC!Password9", "remember_me": True},
            format="json",
        )

        # Normal Sign Out stops auto_sign_in but preserves saved member details
        logout_resp = client.post("/api/auth/logout/")
        assert logout_resp.status_code == 200
        assert client.get("/api/auth/me/").status_code == 401

        device_status = client.get("/api/auth/device/")
        assert device_status.status_code == 200
        status_data = device_status.json()
        assert status_data["recognized"] is True
        assert status_data["member"]["email"] == "member@example.com"
        assert status_data["member"]["first_name"] == "Riya"
        assert "token" not in json.dumps(status_data)

        # 1-click saved-member sign-in works without re-entering password
        quick_login = client.post("/api/auth/device/login/", {"keep_signed_in": True}, format="json")
        assert quick_login.status_code == 200
        assert quick_login.json()["user"]["email"] == "member@example.com"
        assert client.get("/api/auth/me/").status_code == 200

        # Forgetting device revokes token & clears cookies
        forget_resp = client.post("/api/auth/device/forget/")
        assert forget_resp.status_code == 200
        assert forget_resp.json()["recognized"] is False
        assert client.get("/api/auth/device/").json() == {"recognized": False}
        device = TrustedDevice.objects.get(user=user)
        assert device.revoked_at is not None

    def test_session_only_login_can_upgrade_via_remember_endpoint(self):
        user = User.objects.create_user(
            email="temp@example.com",
            password="StrongSSC!Password9",
            email_verified=True,
        )
        client = APIClient()
        login_resp = client.post(
            "/api/auth/login/",
            {"email": "temp@example.com", "password": "StrongSSC!Password9", "remember_me": False},
            format="json",
        )
        assert login_resp.status_code == 200
        assert login_resp.json()["device_session"]["is_device_remembered"] is False
        assert not TrustedDevice.objects.filter(user=user).exists()

        # User accepts "Want to keep signed in on this device?" prompt
        rem_resp = client.post(
            "/api/auth/device/remember/",
            {"keep_signed_in": True, "save_member_details": True},
            format="json",
        )
        assert rem_resp.status_code == 200
        assert rem_resp.json()["device_session"]["is_device_remembered"] is True
        assert rem_resp.cookies["lexi_device_hint"].value == "1"
        assert TrustedDevice.objects.filter(user=user, revoked_at__isnull=True).exists()
