from datetime import datetime, timedelta
from datetime import timezone as dt_timezone
from zoneinfo import ZoneInfo

import pytest
from rest_framework.exceptions import ValidationError

from accounts.models import User
from study.models import ReviewLog, UserItemProgress
from study.services.fsrs_service import build_queue, review_item
from vocab.models import VocabItem

IST = ZoneInfo("Asia/Kolkata")


def _make_item(idx: int, item_type: str = "synonym", is_active: bool = True) -> VocabItem:
    return VocabItem.objects.create(
        item_type=item_type,
        headword=f"Word{idx}",
        slug=f"word{idx}-{item_type}",
        meaning=f"Detailed meaning for word {idx}.",
        synonyms=[f"syn{idx}"],
        antonyms=[f"ant{idx}"],
        example_sentence=f"Sentence using Word{idx}.",
        difficulty=2,
        frequency_score=100 - idx,
        is_active=is_active,
    )


@pytest.mark.django_db
class TestFsrsService:
    def test_interval_grows_on_repeated_good_and_again_increments_lapses(self):
        user = User.objects.create_user(email="fsrs@example.com", password="StrongSSC!Password9")
        item = _make_item(1)
        t0 = datetime(2026, 12, 1, 9, 0, tzinfo=IST).astimezone(dt_timezone.utc)

        # First review: Good -> Learning step 1 (10m)
        r1 = review_item(user=user, item=item, rating=3, reaction_ms=2500, now=t0)
        assert r1["speed_gate_applied"] is False
        assert ReviewLog.objects.count() == 1

        # Second review after due -> graduates to Review with >= 1 day interval
        t1 = r1["due"] + timedelta(minutes=1)
        r2 = review_item(user=user, item=item, rating=3, reaction_ms=2200, now=t1)
        first_review_interval = r2["scheduled_days"]
        assert first_review_interval >= 1

        # Third review after due -> interval grows further
        t2 = r2["due"] + timedelta(hours=1)
        r3 = review_item(user=user, item=item, rating=3, reaction_ms=2000, now=t2)
        assert r3["scheduled_days"] > first_review_interval

        # Review Again on a graduated Review card -> increments lapses and shortens next due interval
        t3 = r3["due"] + timedelta(hours=1)
        r4 = review_item(user=user, item=item, rating=1, reaction_ms=4000, now=t3)
        assert r4["lapses"] == 1
        assert r4["scheduled_days"] <= 1

    def test_speed_gate_downgrades_slow_easy_and_clamps_reaction_ms(self):
        user = User.objects.create_user(email="speed@example.com", password="StrongSSC!Password9")
        item = _make_item(2)
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=IST).astimezone(dt_timezone.utc)

        res = review_item(user=user, item=item, rating=4, reaction_ms=150_000, now=t0)
        assert res["speed_gate_applied"] is True
        log = ReviewLog.objects.get(user=user, item=item)
        assert log.speed_gate_applied is True
        assert log.rating == 3  # Downgraded Easy(4) -> Good(3)
        assert log.reaction_ms == 120_000  # Clamped at max 120000

        # Negative reaction_ms clamps to 0
        item2 = _make_item(3)
        review_item(user=user, item=item2, rating=3, reaction_ms=-500, now=t0)
        log2 = ReviewLog.objects.get(user=user, item=item2)
        assert log2.reaction_ms == 0

    def test_learning_agains_do_not_increment_lapses_or_flag_leech(self):
        user = User.objects.create_user(email="learn_again@example.com", password="StrongSSC!Password9")
        item = _make_item(4)
        t = datetime(2026, 12, 1, 10, 0, tzinfo=IST).astimezone(dt_timezone.utc)

        r1 = review_item(user=user, item=item, rating=1, reaction_ms=3000, now=t)
        r2 = review_item(user=user, item=item, rating=1, reaction_ms=3000, now=t + timedelta(minutes=2))
        r3 = review_item(user=user, item=item, rating=1, reaction_ms=3000, now=t + timedelta(minutes=4))
        assert r1["lapses"] == 0
        assert r2["lapses"] == 0
        assert r3["lapses"] == 0
        assert r3["is_leech"] is False

    def test_review_lapses_flag_leech_at_three(self):
        user = User.objects.create_user(email="leech@example.com", password="StrongSSC!Password9")
        item = _make_item(14)
        t = datetime(2026, 12, 1, 10, 0, tzinfo=IST).astimezone(dt_timezone.utc)

        # Graduate card from Learning -> Review
        r = review_item(user=user, item=item, rating=3, reaction_ms=2000, now=t)
        r = review_item(user=user, item=item, rating=3, reaction_ms=2000, now=r["due"] + timedelta(minutes=1))
        assert r["state"] == 2  # State.Review

        # Lapse 1 from Review -> enters Relearning
        r = review_item(user=user, item=item, rating=1, reaction_ms=3000, now=r["due"] + timedelta(hours=1))
        assert r["state"] == 3  # State.Relearning
        assert r["lapses"] == 1
        assert r["is_leech"] is False

        # Again while still in Relearning must NOT increment lapses
        r = review_item(user=user, item=item, rating=1, reaction_ms=3000, now=r["due"] + timedelta(minutes=1))
        assert r["state"] == 3
        assert r["lapses"] == 1

        # Re-graduate to Review, then Lapse 2
        r = review_item(user=user, item=item, rating=3, reaction_ms=2000, now=r["due"] + timedelta(minutes=1))
        assert r["state"] == 2
        r = review_item(user=user, item=item, rating=1, reaction_ms=3000, now=r["due"] + timedelta(hours=1))
        assert r["lapses"] == 2
        assert r["is_leech"] is False

        # Re-graduate to Review, then Lapse 3 -> flagged as leech
        r = review_item(user=user, item=item, rating=3, reaction_ms=2000, now=r["due"] + timedelta(minutes=1))
        assert r["state"] == 2
        r = review_item(user=user, item=item, rating=1, reaction_ms=3000, now=r["due"] + timedelta(hours=1))
        assert r["lapses"] == 3
        assert r["is_leech"] is True

    def test_inactive_item_cannot_be_reviewed(self):
        user = User.objects.create_user(email="inact@example.com", password="StrongSSC!Password9")
        inactive = _make_item(5, is_active=False)
        with pytest.raises(ValidationError):
            review_item(user=user, item=inactive, rating=3, reaction_ms=1500)

    def test_streak_same_day_next_day_and_gap_reset(self):
        user = User.objects.create_user(email="streak@example.com", password="StrongSSC!Password9")
        item = _make_item(6)

        day1 = datetime(2026, 12, 1, 8, 0, tzinfo=IST).astimezone(dt_timezone.utc)
        res1 = review_item(user=user, item=item, rating=3, reaction_ms=1500, now=day1)
        assert res1["streak"]["current"] == 1
        assert res1["streak"]["longest"] == 1

        # Same IST day later -> no double count
        day1_evening = datetime(2026, 12, 1, 23, 0, tzinfo=IST).astimezone(dt_timezone.utc)
        res1b = review_item(user=user, item=item, rating=3, reaction_ms=1500, now=day1_evening)
        assert res1b["streak"]["current"] == 1

        # Next IST day -> increments to 2
        day2 = datetime(2026, 12, 2, 7, 30, tzinfo=IST).astimezone(dt_timezone.utc)
        res2 = review_item(user=user, item=item, rating=3, reaction_ms=1500, now=day2)
        assert res2["streak"]["current"] == 2
        assert res2["streak"]["longest"] == 2

        # Skip Dec 3 completely -> Dec 4 resets current_streak to 1, longest stays 2
        day4 = datetime(2026, 12, 4, 9, 0, tzinfo=IST).astimezone(dt_timezone.utc)
        res4 = review_item(user=user, item=item, rating=3, reaction_ms=1500, now=day4)
        assert res4["streak"]["current"] == 1
        assert res4["streak"]["longest"] == 2

    def test_streak_freeze_earned_at_7_days_and_protects_missed_day(self):
        from study.services.streak import record_study_activity

        user = User.objects.create_user(email="freeze@example.com", password="StrongSSC!Password9")
        assert user.streak_freezes == 0

        # Study 7 consecutive IST days -> earns 1 streak freeze
        base = datetime(2026, 12, 1, 9, 0, tzinfo=IST).astimezone(dt_timezone.utc)
        for offset in range(7):
            record_study_activity(user, now_utc=base + timedelta(days=offset))
        user.refresh_from_db()
        assert user.current_streak == 7
        assert user.streak_freezes == 1

        # Miss day 8 (offset=7), study on day 9 (offset=8) -> freeze consumed, streak stays alive at 8
        record_study_activity(user, now_utc=base + timedelta(days=8))
        user.refresh_from_db()
        assert user.current_streak == 8
        assert user.streak_freezes == 0
        assert user.streak_freeze_used_on == (base + timedelta(days=7)).astimezone(IST).date()


@pytest.mark.django_db
class TestQueueBuilder:
    def test_due_before_new_daily_cap_inactive_and_interleaving(self):
        user = User.objects.create_user(email="q@example.com", password="StrongSSC!Password9")
        other_user = User.objects.create_user(email="other@example.com", password="StrongSSC!Password9")
        user.preference.daily_new_limit = 5
        user.preference.save()

        # Empty DB edge case
        empty_q = build_queue(user)
        assert empty_q.due_count == 0
        assert empty_q.new_count == 0
        assert empty_q.cards == []

        # Create 6 synonyms + 2 idioms + 1 inactive item
        syns = [_make_item(i, "synonym") for i in range(1, 7)]
        idioms = [_make_item(i, "idiom") for i in range(7, 9)]
        _make_item(9, "antonym", is_active=False)

        now = datetime(2026, 12, 1, 10, 0, tzinfo=IST).astimezone(dt_timezone.utc)

        # Make syns[0] due yesterday (other_user also has progress on idioms[0], must not leak)
        UserItemProgress.objects.create(
            user=user,
            item=syns[0],
            state=2,
            due=now - timedelta(hours=5),
            last_review=now - timedelta(days=2),
            first_reviewed_at=now - timedelta(days=2),
            reps=2,
        )
        UserItemProgress.objects.create(
            user=other_user,
            item=idioms[0],
            state=2,
            due=now - timedelta(hours=10),
            last_review=now - timedelta(days=3),
            first_reviewed_at=now - timedelta(days=3),
            reps=2,
        )

        q = build_queue(user, now=now)
        assert q.due_count == 1
        assert q.new_remaining_today == 5
        assert q.new_count == 5
        assert len(q.cards) == 6
        assert q.cards[0].is_new is False
        assert q.cards[0].item.id == syns[0].id
        assert all(c.item.is_active for c in q.cards)

        # Check interleaving: never >3 consecutive same item_type when alternatives exist
        types = [c.item.item_type for c in q.cards]
        max_run = 1
        run = 1
        for i in range(1, len(types)):
            run = run + 1 if types[i] == types[i - 1] else 1
            max_run = max(max_run, run)
        assert max_run <= 3
