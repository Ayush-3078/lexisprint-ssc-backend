from datetime import datetime, timedelta
from datetime import timezone as dt_timezone

import pytest
from django.utils import timezone
from rest_framework.test import APIClient

from accounts.models import User
from quizzes.models import QuizPreset, QuizSession
from quizzes.services.grader import save_quiz_answer, start_quiz_session, submit_quiz_session
from study.models import ReviewLog, UserItemProgress
from study.services.fsrs_service import review_item
from vocab.models import VocabItem


def _seed_analytics_pool():
    items = []
    for i in range(4):
        items.append(
            VocabItem.objects.create(
                item_type="synonym" if i < 2 else "antonym",
                headword=f"AWord{i}",
                slug=f"aword-{i}",
                meaning=f"Meaning {i}",
                synonyms=[f"asyn{i}a", f"asyn{i}b"],
                antonyms=[f"aant{i}a", f"aant{i}b"],
                example_sentence=f"Sentence {i}.",
                difficulty=(i % 3) + 1,
            )
        )
    for i in range(4):
        items.append(
            VocabItem.objects.create(
                item_type="idiom",
                headword=f"AIdiom {i}",
                slug=f"aidiom-{i}",
                meaning=f"Idiom meaning {i}",
                synonyms=[],
                antonyms=[],
                example_sentence=f"Idiom sentence {i}.",
                difficulty=1,
            )
        )
    return items


@pytest.mark.django_db
class TestAnalyticsApi:
    def test_zero_data_overview_returns_empty_arrays_and_nulls(self):
        _seed_analytics_pool()
        user = User.objects.create_user(email="empty@example.com", password="StrongSSC!Password9")
        client = APIClient()

        assert client.get("/api/analytics/overview/").status_code == 401

        client.force_authenticate(user=user)
        assert client.get("/api/analytics/overview/?days=15").status_code == 400

        resp = client.get("/api/analytics/overview/?days=30")
        assert resp.status_code == 200
        data = resp.json()
        assert data["window_days"] == 30
        assert data["reviews_per_day"] == []
        assert data["study_days_calendar"] == []
        assert data["true_retention"]["overall"] is None
        assert data["true_retention"]["by_item_type"] == []
        assert data["reaction_ms"]["overall_avg"] is None
        assert data["reaction_ms"]["overall_median"] is None
        assert data["reaction_ms"]["per_day"] == []
        assert data["reaction_ms"]["per_item_type"] == []
        assert data["rating_distribution"] == []
        assert data["due_forecast"] == []
        assert data["quiz_trend"] == []
        assert data["weakest_items"] == []
        assert data["maturity"] == {
            "new": 8,
            "learning": 0,
            "young": 0,
            "mature": 0,
            "total_active": 8,
        }
        assert data["totals"]["total_reviews"] == 0

    def test_overview_metrics_bounded_queries_ist_dates_and_user_isolation(
        self, django_assert_max_num_queries
    ):
        items = _seed_analytics_pool()
        user = User.objects.create_user(email="ana@example.com", password="StrongSSC!Password9")
        other = User.objects.create_user(email="other_ana@example.com", password="StrongSSC!Password9")

        # 2026-12-01T19:00:00Z == 2026-12-02 00:30:00 Asia/Kolkata
        now_utc = timezone.now()
        ist_midnight_utc = datetime(
            now_utc.year, now_utc.month, now_utc.day, 19, 0, tzinfo=dt_timezone.utc
        ) - timedelta(days=1)

        # Progress rows across learning, young (<21d), and mature (>=21d)
        UserItemProgress.objects.create(
            user=user,
            item=items[0],
            state=UserItemProgress.FsrsState.REVIEW,
            stability=30.0,
            due=now_utc + timedelta(days=2),
            last_review=now_utc - timedelta(days=1),
            reps=4,
            lapses=3,
            is_leech=True,
        )
        UserItemProgress.objects.create(
            user=user,
            item=items[1],
            state=UserItemProgress.FsrsState.REVIEW,
            stability=10.0,
            due=now_utc + timedelta(days=1),
            last_review=now_utc - timedelta(days=1),
            reps=2,
            lapses=0,
        )
        UserItemProgress.objects.create(
            user=user,
            item=items[4],
            state=UserItemProgress.FsrsState.LEARNING,
            stability=1.0,
            due=now_utc,
            last_review=now_utc,
            reps=1,
            lapses=0,
        )

        # Other user's data must not leak
        UserItemProgress.objects.create(
            user=other,
            item=items[2],
            state=UserItemProgress.FsrsState.REVIEW,
            stability=40.0,
            last_review=now_utc,
            is_leech=True,
            lapses=5,
        )
        ReviewLog.objects.create(
            user=other,
            item=items[2],
            rating=1,
            reaction_ms=9999,
            state_before=2,
            state_after=3,
            reviewed_at=now_utc,
        )

        # Review logs for user: 2 in Review state (1 Good, 1 Again -> 50% retention), 1 in Learning
        ReviewLog.objects.create(
            user=user,
            item=items[0],
            rating=1,
            reaction_ms=4000,
            state_before=2,
            state_after=3,
            reviewed_at=now_utc,
        )
        ReviewLog.objects.create(
            user=user,
            item=items[1],
            rating=3,
            reaction_ms=2000,
            state_before=2,
            state_after=2,
            reviewed_at=ist_midnight_utc,
        )
        ReviewLog.objects.create(
            user=user,
            item=items[4],
            rating=3,
            reaction_ms=3000,
            state_before=1,
            state_after=1,
            reviewed_at=now_utc,
        )

        # Submitted quiz session
        preset = QuizPreset.objects.get(code="tier1")
        qsess = start_quiz_session(
            user=user,
            preset=preset,
            mode="mixed",
            question_count=4,
            seed=9,
            now=now_utc - timedelta(minutes=2),
        )
        qlist = list(qsess.questions.order_by("position"))
        save_quiz_answer(session=qsess, question_id=qlist[0].id, selected_index=qlist[0].correct_index, time_spent_ms=800)
        save_quiz_answer(session=qsess, question_id=qlist[1].id, selected_index=(qlist[1].correct_index + 1) % 4, time_spent_ms=900)
        submit_quiz_session(qsess, now=now_utc)

        client = APIClient()
        client.force_authenticate(user=user)
        with django_assert_max_num_queries(8):
            resp = client.get("/api/analytics/overview/?days=30")
        assert resp.status_code == 200
        data = resp.json()

        assert data["totals"]["total_reviews"] == 3
        assert data["true_retention"]["overall"] == 0.5
        assert data["true_retention"]["total_review_state_reviews"] == 2
        assert data["reaction_ms"]["overall_avg"] == 3000
        assert data["reaction_ms"]["overall_median"] == 3000
        assert data["maturity"] == {
            "new": 5,
            "learning": 1,
            "young": 1,
            "mature": 1,
            "total_active": 8,
        }
        assert len(data["due_forecast"]) == 14
        assert len(data["quiz_trend"]) == 1
        assert data["quiz_trend"][0]["accuracy"] == 25.0
        # items[0] is leech with 3 lapses -> must lead weakest_items with reason
        assert data["weakest_items"][0]["item_id"] == items[0].id
        assert "Leech" in data["weakest_items"][0]["reason"]
        # Other user's item is excluded
        assert all(w["item_id"] != items[2].id for w in data["weakest_items"])

    def test_export_import_roundtrip_unknown_slugs_atomic_rollback_and_idempotency(self):
        items = _seed_analytics_pool()
        user = User.objects.create_user(email="port@example.com", password="StrongSSC!Password9")
        client = APIClient()
        client.force_authenticate(user=user)

        review_item(user=user, item=items[0], rating=3, reaction_ms=2500)
        review_item(user=user, item=items[1], rating=4, reaction_ms=1800)
        preset = QuizPreset.objects.get(code="tier1")
        qsess = start_quiz_session(user=user, preset=preset, mode="mixed", question_count=4, seed=3)
        qlist = list(qsess.questions.order_by("position"))
        save_quiz_answer(session=qsess, question_id=qlist[0].id, selected_index=qlist[0].correct_index, time_spent_ms=500)
        submit_quiz_session(qsess)

        export_resp = client.get("/api/analytics/export/")
        assert export_resp.status_code == 200
        assert "attachment;" in export_resp["Content-Disposition"]
        exported = export_resp.json()
        assert exported["schema_version"] == 1
        assert len(exported["progress"]) == 2
        assert len(exported["review_logs"]) == 2
        assert len(exported["quiz_history"]) == 1

        # Clear user study data and reset pref, then inject an unknown slug
        UserItemProgress.objects.filter(user=user).delete()
        ReviewLog.objects.filter(user=user).delete()
        QuizSession.objects.filter(user=user).delete()

        modified = dict(exported)
        modified["progress"] = list(exported["progress"]) + [
            {
                "item_slug": "nonexistent-ghost-word",
                "state": 1,
                "reps": 1,
                "lapses": 0,
            }
        ]

        # Invalid payload fails 400 atomically without partial writes
        bad_payload = dict(exported)
        bad_payload["preferences"] = {"daily_new_limit": 999}
        bad_resp = client.post("/api/analytics/import/", bad_payload, format="json")
        assert bad_resp.status_code == 400
        assert UserItemProgress.objects.filter(user=user).count() == 0

        # Valid import restores everything and reports unknown slug
        imp1 = client.post("/api/analytics/import/", modified, format="json")
        assert imp1.status_code == 200
        d1 = imp1.json()
        assert d1["imported"]["progress_upserted"] == 2
        assert d1["imported"]["review_logs_added"] == 2
        assert d1["imported"]["quiz_sessions_added"] == 1
        assert d1["skipped_unknown_slugs"] == ["nonexistent-ghost-word"]

        # Re-importing the exact same payload is idempotent
        imp2 = client.post("/api/analytics/import/", modified, format="json")
        assert imp2.status_code == 200
        d2 = imp2.json()
        assert d2["imported"]["review_logs_added"] == 0
        assert d2["imported"]["quiz_sessions_added"] == 0
        assert ReviewLog.objects.filter(user=user).count() == 2
        assert QuizSession.objects.filter(user=user).count() == 1

    def test_reset_one_item_progress_and_weak_queue_mode(self):
        items = _seed_analytics_pool()
        user = User.objects.create_user(email="resetu@example.com", password="StrongSSC!Password9")
        UserItemProgress.objects.create(
            user=user,
            item=items[0],
            state=UserItemProgress.FsrsState.REVIEW,
            stability=5.0,
            last_review=timezone.now(),
            reps=3,
            lapses=2,
            is_leech=False,
        )
        client = APIClient()
        client.force_authenticate(user=user)

        weak_q = client.get("/api/study/queue/?mode=weak")
        assert weak_q.status_code == 200
        assert [c["id"] for c in weak_q.json()["cards"]] == [items[0].id]

        reset_resp = client.post(f"/api/study/items/{items[0].id}/reset/")
        assert reset_resp.status_code == 200
        assert reset_resp.json()["reset"] is True
        assert UserItemProgress.objects.filter(user=user, item=items[0]).count() == 0
