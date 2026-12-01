from __future__ import annotations

from collections import defaultdict
from datetime import datetime, time, timedelta
from datetime import timezone as dt_timezone
from statistics import mean, median
from typing import Any
from zoneinfo import ZoneInfo

from django.db.models import Count, Q
from django.utils import timezone

from accounts.models import User
from quizzes.models import QuizQuestion, QuizSession
from study.models import ReviewLog, UserItemProgress
from vocab.models import VocabItem

IST_TZ = ZoneInfo("Asia/Kolkata")
HEATMAP_DAYS = 84  # 12 weeks
FORECAST_DAYS = 14
RATING_LABELS = {
    1: "Again",
    2: "Hard",
    3: "Good",
    4: "Easy",
}


def _to_ist_date(dt: datetime):
    if timezone.is_naive(dt):
        dt = timezone.make_aware(dt, dt_timezone.utc)
    return dt.astimezone(IST_TZ).date()


def build_analytics_overview(
    user: User,
    *,
    days: int = 30,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute bounded-query learner analytics in Asia/Kolkata with clean zero-data handling."""
    now_utc = now or timezone.now()
    if timezone.is_naive(now_utc):
        now_utc = timezone.make_aware(now_utc, dt_timezone.utc)
    else:
        now_utc = now_utc.astimezone(dt_timezone.utc)

    today_ist = now_utc.astimezone(IST_TZ).date()
    window_start_ist = today_ist - timedelta(days=days - 1)
    window_start_utc = datetime.combine(window_start_ist, time.min, tzinfo=IST_TZ).astimezone(
        dt_timezone.utc
    )
    heatmap_start_ist = today_ist - timedelta(days=HEATMAP_DAYS - 1)

    # Query 1: User review logs (all-time totals + windowed metrics + 12-week calendar)
    log_rows = list(
        ReviewLog.objects.filter(user=user).values_list(
            "reviewed_at",
            "rating",
            "reaction_ms",
            "state_before",
            "item__item_type",
        )
    )

    total_reviews = len(log_rows)
    all_study_dates = set()
    heatmap_counts: dict[str, int] = defaultdict(int)
    window_daily_counts: dict[str, int] = defaultdict(int)
    window_daily_ms: dict[str, list[int]] = defaultdict(list)
    window_type_ms: dict[str, list[int]] = defaultdict(list)
    window_all_ms: list[int] = []
    rating_counts: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0}

    review_state_total = 0
    review_state_passed = 0
    review_state_by_type_total: dict[str, int] = defaultdict(int)
    review_state_by_type_passed: dict[str, int] = defaultdict(int)
    window_review_count = 0

    for reviewed_at, rating, reaction_ms, state_before, item_type in log_rows:
        d_ist = _to_ist_date(reviewed_at)
        d_iso = d_ist.isoformat()
        all_study_dates.add(d_ist)

        if heatmap_start_ist <= d_ist <= today_ist:
            heatmap_counts[d_iso] += 1

        if window_start_ist <= d_ist <= today_ist:
            window_review_count += 1
            window_daily_counts[d_iso] += 1
            window_daily_ms[d_iso].append(int(reaction_ms))
            window_type_ms[item_type].append(int(reaction_ms))
            window_all_ms.append(int(reaction_ms))
            if rating in rating_counts:
                rating_counts[rating] += 1

            if state_before == UserItemProgress.FsrsState.REVIEW:
                review_state_total += 1
                review_state_by_type_total[item_type] += 1
                if rating != ReviewLog.Rating.AGAIN:
                    review_state_passed += 1
                    review_state_by_type_passed[item_type] += 1

    reviews_per_day = [
        {"date": d, "count": window_daily_counts[d]}
        for d in sorted(window_daily_counts.keys())
    ]

    study_days_calendar = [
        {"date": d, "count": heatmap_counts[d]}
        for d in sorted(heatmap_counts.keys())
    ]

    true_retention_overall = (
        round(review_state_passed / review_state_total, 4)
        if review_state_total > 0
        else None
    )
    true_retention_by_type = [
        {
            "item_type": itype,
            "retention": round(
                review_state_by_type_passed[itype] / review_state_by_type_total[itype], 4
            ),
            "total": review_state_by_type_total[itype],
        }
        for itype in sorted(review_state_by_type_total.keys())
        if review_state_by_type_total[itype] > 0
    ]

    reaction_per_day = [
        {
            "date": d,
            "avg_ms": round(mean(window_daily_ms[d])),
            "median_ms": round(median(window_daily_ms[d])),
            "count": len(window_daily_ms[d]),
        }
        for d in sorted(window_daily_ms.keys())
    ]
    reaction_per_type = [
        {
            "item_type": itype,
            "avg_ms": round(mean(window_type_ms[itype])),
            "median_ms": round(median(window_type_ms[itype])),
            "count": len(window_type_ms[itype]),
        }
        for itype in sorted(window_type_ms.keys())
    ]
    rating_distribution = (
        [
            {"rating": r, "label": RATING_LABELS[r], "count": rating_counts[r]}
            for r in (1, 2, 3, 4)
        ]
        if window_review_count > 0
        else []
    )

    # Query 2: Total active vocab items
    total_active_items = VocabItem.objects.filter(is_active=True).count()

    # Query 3: UserItemProgress rows (maturity breakdown, 14-day due forecast, lapse weak items)
    progress_rows = list(
        UserItemProgress.objects.filter(user=user, item__is_active=True).values(
            "item_id",
            "state",
            "stability",
            "due",
            "last_review",
            "lapses",
            "is_leech",
            "item__headword",
            "item__item_type",
            "item__meaning",
        )
    )

    learning_count = 0
    young_count = 0
    mature_count = 0
    forecast_end_ist = today_ist + timedelta(days=FORECAST_DAYS - 1)
    forecast_buckets: dict[Any, int] = defaultdict(int)
    scheduled_total = 0

    weak_candidates: dict[int, dict[str, Any]] = {}

    for row in progress_rows:
        if row["last_review"] is not None:
            scheduled_total += 1
            if row["state"] in (
                UserItemProgress.FsrsState.LEARNING,
                UserItemProgress.FsrsState.RELEARNING,
            ):
                learning_count += 1
            else:
                stab = row["stability"] or 0.0
                if stab < 21.0:
                    young_count += 1
                else:
                    mature_count += 1

            due_ist = _to_ist_date(row["due"])
            if due_ist <= today_ist:
                forecast_buckets[today_ist] += 1
            elif due_ist <= forecast_end_ist:
                forecast_buckets[due_ist] += 1

        if row["is_leech"] or row["lapses"] > 0:
            weak_candidates[row["item_id"]] = {
                "item_id": row["item_id"],
                "headword": row["item__headword"],
                "item_type": row["item__item_type"],
                "meaning": row["item__meaning"],
                "lapses": int(row["lapses"]),
                "is_leech": bool(row["is_leech"]),
                "quiz_attempts": 0,
                "quiz_accuracy": None,
            }

    new_count = max(0, total_active_items - (learning_count + young_count + mature_count))
    due_forecast = (
        [
            {
                "date": (today_ist + timedelta(days=offset)).isoformat(),
                "due_count": forecast_buckets[today_ist + timedelta(days=offset)],
            }
            for offset in range(FORECAST_DAYS)
        ]
        if scheduled_total > 0
        else []
    )

    # Query 4: Quiz trend from finalized sessions in window
    quiz_sessions = list(
        QuizSession.objects.filter(
            user=user,
            status__in=[QuizSession.Status.SUBMITTED, QuizSession.Status.EXPIRED],
            started_at__gte=window_start_utc,
        )
        .order_by("started_at")
        .values(
            "id",
            "preset_code",
            "mode",
            "status",
            "score",
            "max_score",
            "correct_count",
            "question_count",
            "started_at",
            "finished_at",
        )
    )
    quiz_trend = [
        {
            "session_id": s["id"],
            "date": _to_ist_date(s["finished_at"] or s["started_at"]).isoformat(),
            "preset_code": s["preset_code"],
            "mode": s["mode"],
            "score": s["score"],
            "max_score": s["max_score"],
            "score_percentage": (
                round((s["score"] / s["max_score"]) * 100, 1)
                if s["max_score"] > 0
                else 0.0
            ),
            "accuracy": (
                round((s["correct_count"] / s["question_count"]) * 100, 1)
                if s["question_count"] > 0
                else 0.0
            ),
        }
        for s in quiz_sessions
    ]

    # Query 5: Per-item quiz accuracy for weakest_items
    quiz_item_stats = list(
        QuizQuestion.objects.filter(
            session__user=user,
            session__status__in=[QuizSession.Status.SUBMITTED, QuizSession.Status.EXPIRED],
            is_correct__isnull=False,
        )
        .values("item_id", "item__headword", "item__item_type", "item__meaning")
        .annotate(
            total=Count("id"),
            wrong=Count("id", filter=Q(is_correct=False)),
        )
    )

    for qs_row in quiz_item_stats:
        total_q = int(qs_row["total"])
        if total_q <= 0:
            continue
        wrong_q = int(qs_row["wrong"])
        acc_pct = round(((total_q - wrong_q) / total_q) * 100, 1)
        iid = qs_row["item_id"]
        if iid in weak_candidates:
            weak_candidates[iid]["quiz_attempts"] = total_q
            weak_candidates[iid]["quiz_accuracy"] = acc_pct
        elif acc_pct < 70.0:
            weak_candidates[iid] = {
                "item_id": iid,
                "headword": qs_row["item__headword"],
                "item_type": qs_row["item__item_type"],
                "meaning": qs_row["item__meaning"],
                "lapses": 0,
                "is_leech": False,
                "quiz_attempts": total_q,
                "quiz_accuracy": acc_pct,
            }

    weakest_list: list[dict[str, Any]] = []
    for cand in weak_candidates.values():
        reasons: list[str] = []
        if cand["is_leech"]:
            reasons.append(f"Leech ({cand['lapses']} lapses)")
        elif cand["lapses"] > 0:
            reasons.append(f"{cand['lapses']} lapse(s)")
        if cand["quiz_attempts"] > 0 and cand["quiz_accuracy"] is not None and cand["quiz_accuracy"] < 70.0:
            reasons.append(f"{cand['quiz_accuracy']}% quiz accuracy ({cand['quiz_attempts']} tries)")
        cand["reason"] = "; ".join(reasons) if reasons else "Needs review"
        weakest_list.append(cand)

    weakest_list.sort(
        key=lambda c: (
            not c["is_leech"],
            -c["lapses"],
            c["quiz_accuracy"] if c["quiz_accuracy"] is not None else 101.0,
            c["item_id"],
        )
    )
    weakest_items = weakest_list[:20]

    return {
        "window_days": days,
        "totals": {
            "total_reviews": total_reviews,
            "window_reviews": window_review_count,
            "total_study_days": len(all_study_dates),
            "current_streak": user.current_streak,
            "longest_streak": user.longest_streak,
        },
        "reviews_per_day": reviews_per_day,
        "study_days_calendar": study_days_calendar,
        "true_retention": {
            "overall": true_retention_overall,
            "total_review_state_reviews": review_state_total,
            "by_item_type": true_retention_by_type,
        },
        "reaction_ms": {
            "overall_avg": round(mean(window_all_ms)) if window_all_ms else None,
            "overall_median": round(median(window_all_ms)) if window_all_ms else None,
            "per_day": reaction_per_day,
            "per_item_type": reaction_per_type,
        },
        "rating_distribution": rating_distribution,
        "maturity": {
            "new": new_count,
            "learning": learning_count,
            "young": young_count,
            "mature": mature_count,
            "total_active": total_active_items,
        },
        "due_forecast": due_forecast,
        "quiz_trend": quiz_trend,
        "weakest_items": weakest_items,
    }
