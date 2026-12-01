from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from django.db import transaction
from django.db.models import Case, Count, FloatField, Q, Value, When
from django.utils import timezone
from rest_framework.exceptions import ValidationError

from accounts.models import User
from quizzes.models import QuizPreset, QuizQuestion, QuizSession
from quizzes.services.generator import QUIZ_SUPPORTED_TYPES, generate_questions
from study.models import ReviewLog, UserItemProgress
from vocab.models import VocabItem

SUBMISSION_GRACE_SECONDS = 5
MAX_QUESTION_COUNT = 50


def _weak_item_ids_for_user(user: User) -> list[int]:
    """Identify leeches, lapsed items, or items with <70% accuracy in ReviewLog or QuizQuestion."""
    weak_ids: set[int] = set(
        UserItemProgress.objects.filter(user=user)
        .filter(Q(is_leech=True) | Q(lapses__gt=0))
        .values_list("item_id", flat=True)
    )

    # Low accuracy in ReviewLog (rating == 1 is miss)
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

    # Low accuracy in graded QuizQuestion history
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


def _select_target_items(user: User, mode: str, allowed_types: list[str]) -> list[VocabItem]:
    base_qs = VocabItem.objects.filter(is_active=True)

    if mode == QuizSession.Mode.MIXED:
        types = [t for t in allowed_types if t in QUIZ_SUPPORTED_TYPES]
        return list(base_qs.filter(item_type__in=types))
    if mode == QuizSession.Mode.SYNONYMS:
        return list(base_qs.filter(item_type=VocabItem.ItemType.SYNONYM))
    if mode == QuizSession.Mode.ANTONYMS:
        return list(base_qs.filter(item_type=VocabItem.ItemType.ANTONYM))
    if mode == QuizSession.Mode.IDIOMS:
        return list(base_qs.filter(item_type=VocabItem.ItemType.IDIOM))
    if mode == QuizSession.Mode.BOOKMARKED:
        ids = UserItemProgress.objects.filter(
            user=user, is_bookmarked=True
        ).values_list("item_id", flat=True)
        return list(base_qs.filter(id__in=ids))
    if mode == QuizSession.Mode.LEECHES:
        ids = UserItemProgress.objects.filter(
            user=user, is_leech=True
        ).values_list("item_id", flat=True)
        return list(base_qs.filter(id__in=ids))
    if mode == QuizSession.Mode.WEAK:
        weak_ids = _weak_item_ids_for_user(user)
        return list(base_qs.filter(id__in=weak_ids))

    raise ValidationError({"mode": [f"Unsupported quiz mode '{mode}'."]})


@transaction.atomic
def start_quiz_session(
    *,
    user: User,
    preset: QuizPreset,
    mode: str,
    question_count: int | None = None,
    seconds_per_question: int | None = None,
    seed: int | None = None,
    now: datetime | None = None,
) -> QuizSession:
    """Generate MCQ questions, snapshot preset rules, and persist a new QuizSession."""
    resolved_count = question_count if question_count is not None else preset.question_count
    if resolved_count < 1 or resolved_count > MAX_QUESTION_COUNT:
        raise ValidationError(
            {"question_count": [f"question_count must be between 1 and {MAX_QUESTION_COUNT}."]}
        )

    resolved_spq = (
        seconds_per_question if seconds_per_question is not None else preset.seconds_per_question
    )
    if resolved_spq < 5 or resolved_spq > 120:
        raise ValidationError(
            {"seconds_per_question": ["seconds_per_question must be between 5 and 120."]}
        )

    target_items = _select_target_items(user, mode, list(preset.allowed_item_types or []))
    all_active_items = list(VocabItem.objects.filter(is_active=True))

    generated = generate_questions(
        target_items=target_items,
        all_active_items=all_active_items,
        question_count=resolved_count,
        mode_label=mode,
        seed=seed,
    )

    started_at = now or timezone.now()
    deadline_at = started_at + timedelta(seconds=resolved_count * resolved_spq)

    session = QuizSession.objects.create(
        user=user,
        preset=preset,
        preset_code=preset.code,
        preset_name=preset.name,
        positive_mark=preset.positive_mark,
        negative_mark=preset.negative_mark,
        seconds_per_question=resolved_spq,
        question_count=resolved_count,
        mode=mode,
        status=QuizSession.Status.IN_PROGRESS,
        started_at=started_at,
        deadline_at=deadline_at,
        max_score=round(resolved_count * preset.positive_mark, 2),
    )

    QuizQuestion.objects.bulk_create(
        [
            QuizQuestion(
                session=session,
                position=gq.position,
                item=gq.item,
                question_type=gq.question_type,
                prompt=gq.prompt,
                options=gq.options,
                correct_index=gq.correct_index,
                explanation=gq.explanation,
                distractor_notes=gq.distractor_notes,
            )
            for gq in generated
        ]
    )

    return session


def _effective_cutoff(session: QuizSession) -> datetime:
    return session.deadline_at + timedelta(seconds=SUBMISSION_GRACE_SECONDS)


@transaction.atomic
def _grade_and_finalize(
    session: QuizSession,
    *,
    now: datetime,
    expired: bool,
) -> QuizSession:
    """Lock session and grade all questions once; idempotent if already finalized."""
    locked = QuizSession.objects.select_for_update().get(pk=session.pk)
    if locked.status != QuizSession.Status.IN_PROGRESS:
        return locked

    cutoff = _effective_cutoff(locked)
    questions = list(locked.questions.select_related("item").order_by("position"))

    correct_count = 0
    wrong_count = 0
    skipped_count = 0
    total_time_ms = 0
    requeue_item_ids: list[int] = []

    for q in questions:
        total_time_ms += q.time_spent_ms

        # If late/expired, disregard any answer timestamped after the grace cutoff
        valid_selection = q.selected_index
        if expired and q.answered_at is not None and q.answered_at > cutoff:
            valid_selection = None
            q.selected_index = None

        if valid_selection is None:
            q.is_correct = None
            skipped_count += 1
            requeue_item_ids.append(q.item_id)
        elif valid_selection == q.correct_index:
            q.is_correct = True
            correct_count += 1
        else:
            q.is_correct = False
            wrong_count += 1
            requeue_item_ids.append(q.item_id)

    QuizQuestion.objects.bulk_update(questions, ["selected_index", "is_correct"])

    raw_score = (correct_count * locked.positive_mark) - (wrong_count * locked.negative_mark)
    locked.score = round(raw_score, 2)
    locked.max_score = round(locked.question_count * locked.positive_mark, 2)
    locked.correct_count = correct_count
    locked.wrong_count = wrong_count
    locked.skipped_count = skipped_count
    locked.total_time_ms = total_time_ms
    locked.finished_at = now
    locked.status = (
        QuizSession.Status.EXPIRED if expired else QuizSession.Status.SUBMITTED
    )

    # Re-queue wrong/skipped items that already have UserItemProgress by setting due = now ONLY
    requeued = 0
    if requeue_item_ids:
        requeued = UserItemProgress.objects.filter(
            user=locked.user,
            item_id__in=requeue_item_ids,
        ).update(due=now)
    locked.requeued_count = requeued
    locked.save()
    return locked


def finalize_if_expired(session: QuizSession, *, now: datetime | None = None) -> QuizSession:
    """Lazily finalize an in-progress session if deadline + grace period has elapsed."""
    if session.status != QuizSession.Status.IN_PROGRESS:
        return session
    now_ts = now or timezone.now()
    if now_ts > _effective_cutoff(session):
        return _grade_and_finalize(session, now=now_ts, expired=True)
    return session


@transaction.atomic
def save_quiz_answer(
    *,
    session: QuizSession,
    question_id: int,
    selected_index: int | None,
    time_spent_ms: int,
    now: datetime | None = None,
) -> QuizQuestion:
    """Save or update an answer idempotently while session is open within deadline + grace."""
    now_ts = now or timezone.now()
    locked = QuizSession.objects.select_for_update().get(pk=session.pk)

    if locked.status != QuizSession.Status.IN_PROGRESS:
        raise ValidationError({"session": ["Quiz session has already been submitted."]})

    if now_ts > _effective_cutoff(locked):
        _grade_and_finalize(locked, now=now_ts, expired=True)
        raise ValidationError({"session": ["Quiz deadline has passed; session finalized."]})

    question = locked.questions.filter(pk=question_id).first()
    if question is None:
        raise ValidationError({"question_id": ["Question not found in this quiz session."]})

    question.selected_index = selected_index
    question.time_spent_ms = max(0, min(600_000, int(time_spent_ms)))
    question.answered_at = now_ts if selected_index is not None else None
    question.save(update_fields=["selected_index", "time_spent_ms", "answered_at"])
    return question


def submit_quiz_session(session: QuizSession, *, now: datetime | None = None) -> QuizSession:
    """Grade and finalize session idempotently; double submit returns stored result."""
    now_ts = now or timezone.now()
    if session.status != QuizSession.Status.IN_PROGRESS:
        return session
    is_late = now_ts > _effective_cutoff(session)
    return _grade_and_finalize(session, now=now_ts, expired=is_late)
