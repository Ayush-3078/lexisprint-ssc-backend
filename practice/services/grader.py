from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from django.db import transaction
from django.shortcuts import get_object_or_404

from accounts.models import User, UserPreference
from practice.constants import (
    COMBO_WINDOW_MINUTES,
    MASTERY_PROMOTION_STREAKS,
    MAX_MASTERY_LEVEL,
    MAX_TIME_MS,
    MISTAKE_BANK_EXIT_STREAK,
    XP_COMBO_CAP,
    XP_COMBO_STEP,
    XP_CORRECT,
    XP_MISTAKE_BANK_CORRECT,
    XP_WRONG,
    compute_level_info,
)
from practice.models import PracticeProgress, PracticeQuestion
from study.services.streak import ensure_utc, ist_day_bounds, record_study_activity


def _build_feedback_block(question: PracticeQuestion, selected_index: int | None) -> dict[str, Any]:
    item = question.item
    sentences = (
        list(item.example_sentences)
        if item.example_sentences
        else ([item.example_sentence] if item.example_sentence else [])
    )
    if selected_index is None:
        distractor_explanation = "Marked as 'I don't know'; review the meaning and examples below."
    elif selected_index == question.correct_index:
        ans = question.options[question.correct_index]
        if question.question_type == PracticeQuestion.QuestionType.FILL_BLANK:
            distractor_explanation = f"Correct! '{ans}' completes the sentence naturally."
        elif question.question_type == PracticeQuestion.QuestionType.ODD_ONE_OUT:
            distractor_explanation = f"Correct! '{ans}' is the odd one out (opposite of {item.headword})."
        else:
            distractor_explanation = f"Correct! '{ans}' matches {item.headword}."
    else:
        distractor_explanation = question.distractor_notes.get(
            str(selected_index),
            f"Option '{question.options[selected_index]}' does not match {item.headword}.",
        )

    return {
        "item_id": item.id,
        "headword": item.headword,
        "emoji": item.emoji,
        "meaning": item.meaning,
        "simple_explanation": item.simple_explanation,
        "hindi_gloss": item.hindi_gloss,
        "example_sentences": sentences,
        "mnemonic": item.mnemonic,
        "usage_note": item.usage_note,
        "synonyms": list(item.synonyms or []),
        "antonyms": list(item.antonyms or []),
        "distractor_explanation": distractor_explanation,
    }


def _streak_payload(user: User) -> dict[str, Any]:
    return {
        "current": user.current_streak,
        "longest": user.longest_streak,
        "last_study_date": user.last_study_date,
        "freezes": user.streak_freezes,
        "freeze_used_on": user.streak_freeze_used_on,
    }


def _today_xp_for_user(user: User, now_utc: datetime) -> int:
    day_start, day_end, _ = ist_day_bounds(now_utc)
    return sum(
        PracticeQuestion.objects.filter(
            user=user,
            answered_at__isnull=False,
            answered_at__gte=day_start,
            answered_at__lt=day_end,
        ).values_list("xp_awarded", flat=True)
    )


@transaction.atomic
def grade_practice_answer(
    *,
    user: User,
    question_id: int,
    selected_index: int | None,
    time_ms: int,
    combo: int = 0,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Server-side grade a PracticeQuestion idempotently, updating mastery, Mistake Bank, XP & streak."""
    del combo  # Client combo is never trusted; server recomputes from last 5 min of answers.

    now_utc = ensure_utc(now)
    question_exists = get_object_or_404(PracticeQuestion, pk=question_id, user=user)
    question = (
        PracticeQuestion.objects.select_for_update()
        .select_related("item")
        .get(pk=question_exists.pk, user=user)
    )
    locked_user = User.objects.select_for_update().get(pk=user.pk)
    pref, _ = UserPreference.objects.get_or_create(user=locked_user)

    # Idempotent replay: return stored answer and award 0 additional XP
    if question.answered_at is not None:
        progress = PracticeProgress.objects.filter(
            user=locked_user, item=question.item, track=question.track
        ).first()
        today_xp = _today_xp_for_user(locked_user, now_utc)
        return {
            "question_id": question.id,
            "already_answered": True,
            "correct": bool(question.is_correct),
            "correct_index": question.correct_index,
            "selected_index": question.selected_index,
            "feedback": _build_feedback_block(question, question.selected_index),
            "xp_gained": 0,
            "xp_total": locked_user.xp_total,
            "level": compute_level_info(locked_user.xp_total),
            "level_up": False,
            "today_xp": today_xp,
            "goal_just_reached": False,
            "mastery_level_before": progress.mastery_level if progress else 0,
            "mastery_level_after": progress.mastery_level if progress else 0,
            "in_mistake_bank_after": progress.in_mistake_bank if progress else False,
            "streak": _streak_payload(locked_user),
        }

    clamped_ms = max(0, min(MAX_TIME_MS, int(time_ms)))
    is_correct = selected_index is not None and selected_index == question.correct_index

    # Server recomputes consecutive correct answers within last 5 minutes
    window_start = now_utc - timedelta(minutes=COMBO_WINDOW_MINUTES)
    recent_outcomes = list(
        PracticeQuestion.objects.filter(
            user=locked_user,
            answered_at__isnull=False,
            answered_at__gte=window_start,
            answered_at__lte=now_utc,
        )
        .order_by("-answered_at", "-id")
        .values_list("is_correct", flat=True)[:10]
    )
    prior_combo = 0
    for ok in recent_outcomes:
        if ok:
            prior_combo += 1
        else:
            break
    combo_bonus = min(XP_COMBO_CAP, prior_combo * XP_COMBO_STEP) if is_correct else 0

    progress, _ = PracticeProgress.objects.select_for_update().get_or_create(
        user=locked_user,
        item=question.item,
        track=question.track,
    )
    mastery_before = progress.mastery_level
    was_mistake_bank = progress.in_mistake_bank

    if is_correct:
        progress.correct_streak += 1
        progress.correct_count += 1
        if progress.correct_streak in MASTERY_PROMOTION_STREAKS and progress.mastery_level < MAX_MASTERY_LEVEL:
            progress.mastery_level += 1
        if was_mistake_bank and progress.correct_streak >= MISTAKE_BANK_EXIT_STREAK:
            progress.in_mistake_bank = False
        base_xp = XP_MISTAKE_BANK_CORRECT if was_mistake_bank else XP_CORRECT
        xp_gained = base_xp + combo_bonus
    else:
        progress.in_mistake_bank = True
        progress.correct_streak = 0
        progress.mastery_level = max(0, progress.mastery_level - 1)
        progress.wrong_count += 1
        progress.last_wrong_at = now_utc
        xp_gained = XP_WRONG

    progress.attempts += 1
    progress.last_seen_at = now_utc
    progress.save()

    question.selected_index = selected_index
    question.is_correct = is_correct
    question.time_ms = clamped_ms
    question.xp_awarded = xp_gained
    question.was_mistake_bank = was_mistake_bank
    question.answered_at = now_utc
    question.save(
        update_fields=[
            "selected_index",
            "is_correct",
            "time_ms",
            "xp_awarded",
            "was_mistake_bank",
            "answered_at",
        ]
    )

    prev_level = compute_level_info(locked_user.xp_total)["level"]
    locked_user.xp_total += xp_gained
    locked_user.save(update_fields=["xp_total"])
    record_study_activity(locked_user, now_utc)

    new_level_info = compute_level_info(locked_user.xp_total)
    level_up = new_level_info["level"] > prev_level
    today_xp = _today_xp_for_user(locked_user, now_utc)
    today_xp_before = today_xp - xp_gained
    goal_just_reached = today_xp_before < pref.daily_goal_xp <= today_xp

    return {
        "question_id": question.id,
        "already_answered": False,
        "correct": is_correct,
        "correct_index": question.correct_index,
        "selected_index": selected_index,
        "feedback": _build_feedback_block(question, selected_index),
        "xp_gained": xp_gained,
        "xp_total": locked_user.xp_total,
        "level": new_level_info,
        "level_up": level_up,
        "today_xp": today_xp,
        "goal_just_reached": goal_just_reached,
        "mastery_level_before": mastery_before,
        "mastery_level_after": progress.mastery_level,
        "in_mistake_bank_after": progress.in_mistake_bank,
        "streak": _streak_payload(locked_user),
    }
