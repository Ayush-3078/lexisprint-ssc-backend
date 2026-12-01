from __future__ import annotations

from datetime import datetime, time, timedelta
from datetime import timezone as dt_timezone
from typing import Any
from zoneinfo import ZoneInfo

from django.utils import timezone

from accounts.models import User

IST_TZ = ZoneInfo("Asia/Kolkata")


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
    """Shared Asia/Kolkata daily streak updater used by FSRS study, timed quizzes, and practice."""
    ts = ensure_utc(now_utc)
    _, _, today_ist = ist_day_bounds(ts)

    if locked_user.last_study_date == today_ist:
        return

    if locked_user.last_study_date == (today_ist - timedelta(days=1)):
        locked_user.current_streak += 1
    else:
        locked_user.current_streak = 1

    if locked_user.current_streak > locked_user.longest_streak:
        locked_user.longest_streak = locked_user.current_streak
    locked_user.last_study_date = today_ist
    locked_user.save(
        update_fields=["current_streak", "longest_streak", "last_study_date"]
    )
