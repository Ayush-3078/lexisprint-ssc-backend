from __future__ import annotations

from django.db.models import Count, Q

from accounts.models import User
from quizzes.models import QuizQuestion, QuizSession
from study.models import ReviewLog, UserItemProgress


def get_weak_item_ids(user: User) -> list[int]:
    """Identify leeches, lapsed items, or items with <70% accuracy in ReviewLog or QuizQuestion."""
    weak_ids: set[int] = set(
        UserItemProgress.objects.filter(user=user)
        .filter(Q(is_leech=True) | Q(lapses__gt=0))
        .values_list("item_id", flat=True)
    )

    review_stats = (
        ReviewLog.objects.filter(user=user)
        .values("item_id")
        .annotate(
            total=Count("id"),
            passed=Count("id", filter=Q(rating__gte=2)),
        )
    )
    for row in review_stats:
        if row["total"] > 0 and (row["passed"] / row["total"]) < 0.7:
            weak_ids.add(row["item_id"])

    quiz_stats = (
        QuizQuestion.objects.filter(
            session__user=user,
            session__status__in=[QuizSession.Status.SUBMITTED, QuizSession.Status.EXPIRED],
            is_correct__isnull=False,
        )
        .values("item_id")
        .annotate(
            total=Count("id"),
            correct=Count("id", filter=Q(is_correct=True)),
        )
    )
    for row in quiz_stats:
        if row["total"] > 0 and (row["correct"] / row["total"]) < 0.7:
            weak_ids.add(row["item_id"])

    return list(weak_ids)
