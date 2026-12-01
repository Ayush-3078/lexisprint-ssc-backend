import pytest
from rest_framework.test import APIClient

from accounts.models import User
from study.models import UserItemProgress
from vocab.models import ItemPyqTag, VocabItem


def _seed_items(count: int = 10):
    items = []
    for i in range(count):
        item_type = "synonym" if i % 2 == 0 else "idiom"
        item = VocabItem.objects.create(
            item_type=item_type,
            headword=f"ApiWord{i}",
            slug=f"apiword{i}-{item_type}",
            meaning=f"Meaning for ApiWord{i}.",
            synonyms=[f"s{i}"] if item_type == "synonym" else [],
            antonyms=[f"a{i}"] if item_type == "synonym" else [],
            example_sentence=f"Example sentence {i}.",
            difficulty=(i % 5) + 1,
        )
        ItemPyqTag.objects.create(
            item=item,
            exam="SSC CGL",
            year=2023,
            tier="Tier-1",
            shift="",
        )
        items.append(item)
    return items


@pytest.mark.django_db
class TestStudyApi:
    def test_auth_required_on_study_endpoints(self):
        client = APIClient()
        assert client.get("/api/study/queue/").status_code == 401
        assert client.post("/api/study/review/", {}, format="json").status_code == 401
        assert client.post("/api/study/items/1/bookmark/").status_code == 401
        assert client.get("/api/study/summary/").status_code == 401

    def test_queue_query_count_bounded_and_bookmark_lazy(self, django_assert_max_num_queries):
        user = User.objects.create_user(email="api@example.com", password="StrongSSC!Password9")
        items = _seed_items(12)

        client = APIClient()
        client.force_authenticate(user=user)

        # Toggle bookmark on an unseen item -> does NOT mark it reviewed
        bm_resp = client.post(f"/api/study/items/{items[0].id}/bookmark/")
        assert bm_resp.status_code == 200
        assert bm_resp.json()["is_bookmarked"] is True

        summary_before = client.get("/api/study/summary/").json()
        assert summary_before["total_learned"] == 0

        # Ensure queue runs bounded queries (no N+1 across 12 cards + pyq_tags)
        with django_assert_max_num_queries(10):
            q_resp = client.get("/api/study/queue/?limit=20")
        assert q_resp.status_code == 200
        q_data = q_resp.json()
        assert q_data["new_count"] == 12
        bookmarked_cards = [c for c in q_data["cards"] if c["id"] == items[0].id]
        assert len(bookmarked_cards) == 1
        assert bookmarked_cards[0]["is_bookmarked"] is True
        assert bookmarked_cards[0]["is_new"] is True

    def test_review_validation_early_review_and_csrf_enforced(self):
        user_a = User.objects.create_user(email="ua@example.com", password="StrongSSC!Password9")
        user_b = User.objects.create_user(email="ub@example.com", password="StrongSSC!Password9")
        items = _seed_items(3)

        client = APIClient(enforce_csrf_checks=True)
        csrf_resp = client.get("/api/auth/csrf/")
        csrf_token = csrf_resp.cookies["csrftoken"].value

        login_resp = client.post(
            "/api/auth/login/",
            {"email": "ua@example.com", "password": "StrongSSC!Password9"},
            format="json",
            HTTP_X_CSRFTOKEN=csrf_token,
        )
        assert login_resp.status_code == 200
        csrf_token = login_resp.cookies["csrftoken"].value

        # Missing CSRF token on review -> 403
        no_csrf = client.post(
            "/api/study/review/",
            {"item_id": items[0].id, "rating": 3, "reaction_ms": 2000},
            format="json",
        )
        assert no_csrf.status_code == 403

        # Invalid rating -> 400 with consistent error shape
        bad_rating = client.post(
            "/api/study/review/",
            {"item_id": items[0].id, "rating": 5, "reaction_ms": 2000},
            format="json",
            HTTP_X_CSRFTOKEN=csrf_token,
        )
        assert bad_rating.status_code == 400
        assert bad_rating.json()["error"]["code"] == "validation_error"

        # Valid review on unseen (Learning) card -> 200, lapses stays 0
        r1 = client.post(
            "/api/study/review/",
            {"item_id": items[0].id, "rating": 1, "reaction_ms": 1800},
            format="json",
            HTTP_X_CSRFTOKEN=csrf_token,
        )
        assert r1.status_code == 200
        assert r1.json()["lapses"] == 0

        # Early review allowed (e.g. re-inserting 'Again' card in same session)
        r2 = client.post(
            "/api/study/review/",
            {"item_id": items[0].id, "rating": 3, "reaction_ms": 1500},
            format="json",
            HTTP_X_CSRFTOKEN=csrf_token,
        )
        assert r2.status_code == 200
        assert r2.json()["reps"] == 2

        # Cross-user isolation: user_b still sees all 3 items as unseen
        client_b = APIClient()
        client_b.force_authenticate(user=user_b)
        b_summary = client_b.get("/api/study/summary/").json()
        assert b_summary["total_learned"] == 0
        assert b_summary["new_remaining_today"] == 20
        assert UserItemProgress.objects.filter(user=user_b).count() == 0
