from __future__ import annotations

from datetime import date, datetime
from datetime import timezone as dt_timezone
from typing import Any

from django.db import transaction
from django.utils import timezone
from django.utils.dateparse import parse_date, parse_datetime
from rest_framework.exceptions import ValidationError

from accounts.models import User, UserPreference
from accounts.serializers import UserPreferenceSerializer
from quizzes.models import QuizPreset, QuizQuestion, QuizSession
from study.models import ReviewLog, UserItemProgress
from vocab.models import VocabItem

EXPORT_SCHEMA_VERSION = 1


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if timezone.is_naive(dt):
        dt = timezone.make_aware(dt, dt_timezone.utc)
    return dt.astimezone(dt_timezone.utc).isoformat()


def _parse_dt(raw: Any, field_name: str, *, required: bool = False) -> datetime | None:
    if raw is None or raw == "":
        if required:
            raise ValidationError({field_name: [f"{field_name} is required."]})
        return None
    if not isinstance(raw, str):
        raise ValidationError({field_name: [f"{field_name} must be an ISO datetime string."]})
    parsed = parse_datetime(raw)
    if parsed is None:
        raise ValidationError({field_name: [f"Invalid datetime format for {field_name}."]})
    if timezone.is_naive(parsed):
        parsed = timezone.make_aware(parsed, dt_timezone.utc)
    return parsed.astimezone(dt_timezone.utc)


def _parse_optional_date(raw: Any, field_name: str) -> date | None:
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise ValidationError({field_name: [f"{field_name} must be a YYYY-MM-DD date string."]})
    parsed = parse_date(raw)
    if parsed is None:
        raise ValidationError({field_name: [f"Invalid date format for {field_name}."]})
    return parsed


def export_user_data(user: User) -> dict[str, Any]:
    """Export user's complete study progress, review logs, quiz history, and preferences."""
    pref, _ = UserPreference.objects.get_or_create(user=user)

    progress_rows = (
        UserItemProgress.objects.filter(user=user)
        .select_related("item")
        .order_by("id")
    )
    progress_list = [
        {
            "item_slug": p.item.slug,
            "fsrs_card_state": p.fsrs_card_state,
            "card_id": p.card_id,
            "state": p.state,
            "step": p.step,
            "due": _iso(p.due),
            "stability": p.stability,
            "difficulty": p.difficulty,
            "last_review": _iso(p.last_review),
            "first_reviewed_at": _iso(p.first_reviewed_at),
            "reps": p.reps,
            "lapses": p.lapses,
            "elapsed_days": p.elapsed_days,
            "scheduled_days": p.scheduled_days,
            "avg_reaction_ms": p.avg_reaction_ms,
            "is_bookmarked": p.is_bookmarked,
            "is_leech": p.is_leech,
            "personal_note": p.personal_note,
        }
        for p in progress_rows
    ]

    review_rows = (
        ReviewLog.objects.filter(user=user)
        .select_related("item")
        .order_by("reviewed_at", "id")
    )
    review_list = [
        {
            "item_slug": r.item.slug,
            "rating": r.rating,
            "reaction_ms": r.reaction_ms,
            "state_before": r.state_before,
            "state_after": r.state_after,
            "stability_before": r.stability_before,
            "stability_after": r.stability_after,
            "scheduled_days": r.scheduled_days,
            "speed_gate_applied": r.speed_gate_applied,
            "source": r.source,
            "reviewed_at": _iso(r.reviewed_at),
        }
        for r in review_rows
    ]

    quiz_rows = (
        QuizSession.objects.filter(user=user)
        .prefetch_related("questions__item")
        .order_by("started_at", "id")
    )
    quiz_list = [
        {
            "preset_code": s.preset_code,
            "preset_name": s.preset_name,
            "positive_mark": s.positive_mark,
            "negative_mark": s.negative_mark,
            "seconds_per_question": s.seconds_per_question,
            "question_count": s.question_count,
            "mode": s.mode,
            "status": s.status,
            "started_at": _iso(s.started_at),
            "deadline_at": _iso(s.deadline_at),
            "finished_at": _iso(s.finished_at),
            "score": s.score,
            "max_score": s.max_score,
            "correct_count": s.correct_count,
            "wrong_count": s.wrong_count,
            "skipped_count": s.skipped_count,
            "total_time_ms": s.total_time_ms,
            "requeued_count": s.requeued_count,
            "questions": [
                {
                    "item_slug": q.item.slug,
                    "position": q.position,
                    "question_type": q.question_type,
                    "prompt": q.prompt,
                    "options": q.options,
                    "correct_index": q.correct_index,
                    "selected_index": q.selected_index,
                    "is_correct": q.is_correct,
                    "time_spent_ms": q.time_spent_ms,
                    "answered_at": _iso(q.answered_at),
                    "explanation": q.explanation,
                    "distractor_notes": q.distractor_notes,
                }
                for q in s.questions.all().order_by("position")
            ],
        }
        for s in quiz_rows
    ]

    return {
        "schema_version": EXPORT_SCHEMA_VERSION,
        "exported_at": _iso(timezone.now()),
        "user_email": user.email,
        "streak": {
            "current_streak": user.current_streak,
            "longest_streak": user.longest_streak,
            "last_study_date": (
                user.last_study_date.isoformat() if user.last_study_date else None
            ),
        },
        "preferences": {
            "target_exam": pref.target_exam,
            "daily_new_limit": pref.daily_new_limit,
            "daily_review_limit": pref.daily_review_limit,
            "desired_retention": pref.desired_retention,
            "daily_goal_xp": pref.daily_goal_xp,
            "dark_mode": pref.dark_mode,
            "onboarding_completed": pref.onboarding_completed,
        },
        "progress": progress_list,
        "review_logs": review_list,
        "quiz_history": quiz_list,
    }


def _validate_import_schema(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValidationError({"file": ["Import payload must be a JSON object."]})

    if payload.get("schema_version") != EXPORT_SCHEMA_VERSION:
        raise ValidationError(
            {"schema_version": [f"Unsupported schema_version; expected {EXPORT_SCHEMA_VERSION}."]}
        )

    for key in ("progress", "review_logs", "quiz_history"):
        if not isinstance(payload.get(key), list):
            raise ValidationError({key: [f"'{key}' must be a list."]})

    if "preferences" in payload and not isinstance(payload["preferences"], dict):
        raise ValidationError({"preferences": ["'preferences' must be an object."]})

    return payload


@transaction.atomic
def import_user_data(user: User, payload: Any) -> dict[str, Any]:
    """Validate and idempotently restore exported progress, logs, quizzes, and preferences."""
    data = _validate_import_schema(payload)

    # Validate & restore preferences if provided
    preferences_updated = False
    pref_data = data.get("preferences")
    if pref_data is not None:
        pref, _ = UserPreference.objects.get_or_create(user=user)
        pref_ser = UserPreferenceSerializer(instance=pref, data=pref_data, partial=True)
        pref_ser.is_valid(raise_exception=True)
        pref_ser.save()
        preferences_updated = True

    # Restore streak safely if provided
    streak_data = data.get("streak")
    if isinstance(streak_data, dict):
        cur = streak_data.get("current_streak")
        longest = streak_data.get("longest_streak")
        last_d = _parse_optional_date(streak_data.get("last_study_date"), "streak.last_study_date")
        if cur is not None:
            if not isinstance(cur, int) or cur < 0:
                raise ValidationError({"streak.current_streak": ["Must be a non-negative integer."]})
            user.current_streak = cur
        if longest is not None:
            if not isinstance(longest, int) or longest < 0:
                raise ValidationError({"streak.longest_streak": ["Must be a non-negative integer."]})
            user.longest_streak = max(longest, user.current_streak)
        if "last_study_date" in streak_data:
            user.last_study_date = last_d
        user.save(update_fields=["current_streak", "longest_streak", "last_study_date"])

    # Resolve all referenced item slugs in one query
    all_slugs: set[str] = set()
    for p in data["progress"]:
        if not isinstance(p, dict) or not isinstance(p.get("item_slug"), str):
            raise ValidationError({"progress": ["Each progress item must have 'item_slug'."]})
        all_slugs.add(p["item_slug"])
    for r in data["review_logs"]:
        if not isinstance(r, dict) or not isinstance(r.get("item_slug"), str):
            raise ValidationError({"review_logs": ["Each review log must have 'item_slug'."]})
        all_slugs.add(r["item_slug"])
    for s in data["quiz_history"]:
        if not isinstance(s, dict) or not isinstance(s.get("questions"), list):
            raise ValidationError({"quiz_history": ["Each quiz session must include 'questions' list."]})
        for q in s["questions"]:
            if not isinstance(q, dict) or not isinstance(q.get("item_slug"), str):
                raise ValidationError({"quiz_history": ["Each quiz question must have 'item_slug'."]})
            all_slugs.add(q["item_slug"])

    items_by_slug = VocabItem.objects.in_bulk(list(all_slugs), field_name="slug")
    skipped_slugs: set[str] = set()

    # 1. Upsert UserItemProgress
    progress_upserted = 0
    for idx, entry in enumerate(data["progress"]):
        slug = entry["item_slug"]
        item = items_by_slug.get(slug)
        if item is None:
            skipped_slugs.add(slug)
            continue

        state_val = entry.get("state", 1)
        if state_val not in {1, 2, 3}:
            raise ValidationError({f"progress[{idx}].state": ["State must be 1, 2, or 3."]})

        due_dt = _parse_dt(entry.get("due"), f"progress[{idx}].due") or timezone.now()
        last_rev_dt = _parse_dt(entry.get("last_review"), f"progress[{idx}].last_review")
        first_rev_dt = _parse_dt(
            entry.get("first_reviewed_at"), f"progress[{idx}].first_reviewed_at"
        )

        UserItemProgress.objects.update_or_create(
            user=user,
            item=item,
            defaults={
                "fsrs_card_state": entry.get("fsrs_card_state") or {},
                "card_id": entry.get("card_id"),
                "state": state_val,
                "step": entry.get("step"),
                "due": due_dt,
                "stability": entry.get("stability"),
                "difficulty": entry.get("difficulty"),
                "last_review": last_rev_dt,
                "first_reviewed_at": first_rev_dt,
                "reps": max(0, int(entry.get("reps", 0))),
                "lapses": max(0, int(entry.get("lapses", 0))),
                "elapsed_days": max(0, int(entry.get("elapsed_days", 0))),
                "scheduled_days": max(0, int(entry.get("scheduled_days", 0))),
                "avg_reaction_ms": max(0, int(entry.get("avg_reaction_ms", 0))),
                "is_bookmarked": bool(entry.get("is_bookmarked", False)),
                "is_leech": bool(entry.get("is_leech", False)),
                "personal_note": str(entry.get("personal_note", "")),
            },
        )
        progress_upserted += 1

    # 2. Idempotently restore ReviewLogs
    existing_logs = set(
        ReviewLog.objects.filter(user=user).values_list(
            "item_id", "reviewed_at", "rating", "reaction_ms", "state_before", "state_after", "source"
        )
    )
    logs_to_create: list[ReviewLog] = []
    for idx, entry in enumerate(data["review_logs"]):
        slug = entry["item_slug"]
        item = items_by_slug.get(slug)
        if item is None:
            skipped_slugs.add(slug)
            continue

        rating = int(entry.get("rating", 0))
        if rating not in {1, 2, 3, 4}:
            raise ValidationError({f"review_logs[{idx}].rating": ["Rating must be 1..4."]})
        state_before = int(entry.get("state_before", 0))
        state_after = int(entry.get("state_after", 0))
        if state_before not in {1, 2, 3} or state_after not in {1, 2, 3}:
            raise ValidationError({f"review_logs[{idx}].state": ["States must be 1, 2, or 3."]})

        reaction_ms = max(0, int(entry.get("reaction_ms", 0)))
        reviewed_at = _parse_dt(
            entry.get("reviewed_at"), f"review_logs[{idx}].reviewed_at", required=True
        )
        source = str(entry.get("source", "flashcard"))[:20]

        dedup_key = (
            item.id,
            reviewed_at,
            rating,
            reaction_ms,
            state_before,
            state_after,
            source,
        )
        if dedup_key in existing_logs:
            continue

        existing_logs.add(dedup_key)
        logs_to_create.append(
            ReviewLog(
                user=user,
                item=item,
                rating=rating,
                reaction_ms=reaction_ms,
                state_before=state_before,
                state_after=state_after,
                stability_before=entry.get("stability_before"),
                stability_after=entry.get("stability_after"),
                scheduled_days=max(0, int(entry.get("scheduled_days", 0))),
                speed_gate_applied=bool(entry.get("speed_gate_applied", False)),
                source=source,
                reviewed_at=reviewed_at,
            )
        )
    if logs_to_create:
        ReviewLog.objects.bulk_create(logs_to_create)

    # 3. Idempotently restore QuizSessions & QuizQuestions
    presets_by_code = {p.code: p for p in QuizPreset.objects.all()}
    existing_sessions = set(
        QuizSession.objects.filter(user=user).values_list(
            "started_at", "preset_code", "mode", "question_count"
        )
    )
    sessions_added = 0
    for idx, entry in enumerate(data["quiz_history"]):
        started_at = _parse_dt(
            entry.get("started_at"), f"quiz_history[{idx}].started_at", required=True
        )
        deadline_at = _parse_dt(
            entry.get("deadline_at"), f"quiz_history[{idx}].deadline_at", required=True
        )
        finished_at = _parse_dt(entry.get("finished_at"), f"quiz_history[{idx}].finished_at")
        preset_code = str(entry.get("preset_code", "tier1"))[:40]
        mode = str(entry.get("mode", QuizSession.Mode.MIXED))[:20]
        q_count = int(entry.get("question_count", 1))
        if q_count < 1:
            raise ValidationError({f"quiz_history[{idx}].question_count": ["Must be >= 1."]})

        sess_key = (started_at, preset_code, mode, q_count)
        if sess_key in existing_sessions:
            for q in entry["questions"]:
                if q["item_slug"] not in items_by_slug:
                    skipped_slugs.add(q["item_slug"])
            continue

        valid_questions: list[tuple[VocabItem, dict[str, Any]]] = []
        for q_entry in entry["questions"]:
            q_slug = q_entry["item_slug"]
            q_item = items_by_slug.get(q_slug)
            if q_item is None:
                skipped_slugs.add(q_slug)
                continue
            options = q_entry.get("options")
            if not isinstance(options, list) or len(options) != 4:
                raise ValidationError(
                    {f"quiz_history[{idx}].questions": ["Each question must have 4 options."]}
                )
            valid_questions.append((q_item, q_entry))

        if not valid_questions:
            continue

        session = QuizSession.objects.create(
            user=user,
            preset=presets_by_code.get(preset_code),
            preset_code=preset_code,
            preset_name=str(entry.get("preset_name", preset_code))[:120],
            positive_mark=float(entry.get("positive_mark", 2.0)),
            negative_mark=float(entry.get("negative_mark", 0.5)),
            seconds_per_question=max(5, int(entry.get("seconds_per_question", 36))),
            question_count=q_count,
            mode=mode,
            status=str(entry.get("status", QuizSession.Status.SUBMITTED))[:20],
            started_at=started_at,
            deadline_at=deadline_at,
            finished_at=finished_at,
            score=float(entry.get("score", 0.0)),
            max_score=float(entry.get("max_score", 0.0)),
            correct_count=max(0, int(entry.get("correct_count", 0))),
            wrong_count=max(0, int(entry.get("wrong_count", 0))),
            skipped_count=max(0, int(entry.get("skipped_count", 0))),
            total_time_ms=max(0, int(entry.get("total_time_ms", 0))),
            requeued_count=max(0, int(entry.get("requeued_count", 0))),
        )
        QuizQuestion.objects.bulk_create(
            [
                QuizQuestion(
                    session=session,
                    position=int(qe["position"]),
                    item=q_item,
                    question_type=str(qe["question_type"]),
                    prompt=str(qe["prompt"]),
                    options=[str(o) for o in qe["options"]],
                    correct_index=int(qe["correct_index"]),
                    selected_index=qe.get("selected_index"),
                    is_correct=qe.get("is_correct"),
                    time_spent_ms=max(0, int(qe.get("time_spent_ms", 0))),
                    answered_at=_parse_dt(
                        qe.get("answered_at"), f"quiz_history[{idx}].questions.answered_at"
                    ),
                    explanation=str(qe.get("explanation", "")),
                    distractor_notes=qe.get("distractor_notes") or {},
                )
                for q_item, qe in valid_questions
            ]
        )
        existing_sessions.add(sess_key)
        sessions_added += 1

    return {
        "imported": {
            "preferences_updated": preferences_updated,
            "progress_upserted": progress_upserted,
            "review_logs_added": len(logs_to_create),
            "quiz_sessions_added": sessions_added,
        },
        "skipped_unknown_slugs": sorted(skipped_slugs),
    }
