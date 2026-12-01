from __future__ import annotations

from datetime import datetime, time, timedelta
from datetime import timezone as dt_timezone
from typing import Any
from zoneinfo import ZoneInfo

from django.utils import timezone

from accounts.models import User

IST_TZ = ZoneInfo("Asia/Kolkata")
MAX_STREAK_FREEZES = 3


def ensure_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return timezone.now().astimezone(dt_timezone.utc)
    if timezone.is_naive(dt):
        return timezone.make_aware(dt, dt_timezone.utc)
    return dt.astimezone(dt_timezone.utc)


def ist_day_bounds(now_utc: datetime) -> tuple[datetime, datetime, Any]:
    now_ist = now_utc.astimezone(IST_TZ)
    today_ist = now_ist.date()
    start_ist = datetime.combine(today_ist, time.min, tzinfo=IST_TZ)
    end_ist = start_ist + timedelta(days=1)
    return start_ist.astimezone(dt_timezone.utc), end_ist.astimezone(dt_timezone.utc), today_ist


def record_study_activity(locked_user: User, now_utc: datetime | None = None) -> None:
    """Shared Asia/Kolkata daily streak updater with automatic 1-day Streak Freeze support."""
    ts = ensure_utc(now_utc)
    _, _, today_ist = ist_day_bounds(ts)

    if locked_user.last_study_date == today_ist:
        return

    update_fields = ["current_streak", "longest_streak", "last_study_date"]

    if locked_user.last_study_date == (today_ist - timedelta(days=1)):
        locked_user.current_streak += 1
    elif (
        locked_user.last_study_date == (today_ist - timedelta(days=2))
        and locked_user.current_streak > 0
        and locked_user.streak_freezes > 0
    ):
        # Missed exactly 1 day -> consume 1 freeze to preserve streak
        locked_user.streak_freezes -= 1
        locked_user.streak_freeze_used_on = today_ist - timedelta(days=1)
        locked_user.current_streak += 1
        update_fields.extend(["streak_freezes", "streak_freeze_used_on"])
    else:
        locked_user.current_streak = 1

    # Reward +1 freeze every 7-day milestone up to MAX_STREAK_FREEZES
    if (
        locked_user.current_streak > 0
        and locked_user.current_streak % 7 == 0
        and locked_user.streak_freezes < MAX_STREAK_FREEZES
    ):
        locked_user.streak_freezes += 1
        if "streak_freezes" not in update_fields:
            update_fields.append("streak_freezes")

    if locked_user.current_streak > locked_user.longest_streak:
        locked_user.longest_streak = locked_user.current_streak
    locked_user.last_study_date = today_ist
    locked_user.save(update_fields=update_fields)
