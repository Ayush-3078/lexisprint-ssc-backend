from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from datetime import timezone as dt_timezone
from typing import Any
from zoneinfo import ZoneInfo

from django.db import transaction
from django.utils import timezone
from fsrs import Card, Rating, Scheduler, State
from rest_framework.exceptions import ValidationError

from accounts.models import DEFAULT_FOCUS_TRACKS, LearnerProfile, User, UserPreference
from study.models import ReviewLog, UserItemProgress
from study.services.streak import IST_TZ, ensure_utc, ist_day_bounds, record_study_activity
from study.services.weakness import get_weak_item_ids
from vocab.models import VocabItem, learner_visible_vocab_q
from vocab.utils import normalize_headword

MAX_REACTION_MS = 120_000
SPEED_GATE_THRESHOLD_MS = 10_000
LEECH_LAPSE_THRESHOLD = 3
MAX_CONSECUTIVE_SAME_TYPE = 3


@dataclass
class QueueCard:
    item: VocabItem
    is_bookmarked: bool
    is_new: bool


@dataclass
class StudyQueueResult:
    due_count: int
    new_remaining_today: int
    new_count: int
    cards: list[QueueCard]


def _ensure_utc(dt: datetime | None) -> datetime:
    return ensure_utc(dt)


def _ist_day_bounds(now_utc: datetime) -> tuple[datetime, datetime, Any]:
    return ist_day_bounds(now_utc)


def clamp_reaction_ms(reaction_ms: int) -> int:
    """Clamp reaction latency to [0, MAX_REACTION_MS]."""
    return max(0, min(MAX_REACTION_MS, int(reaction_ms)))


def _get_user_preference(user: User) -> UserPreference:
    pref, _ = UserPreference.objects.get_or_create(user=user)
    return pref


def _build_scheduler(desired_retention: float) -> Scheduler:
    return Scheduler(desired_retention=desired_retention)


def _card_from_progress(progress: UserItemProgress) -> Card:
    if progress.fsrs_card_state:
        return Card.from_dict(progress.fsrs_card_state)
    return Card(
        card_id=progress.card_id,
        state=State(progress.state),
        step=progress.step,
        stability=progress.stability,
        difficulty=progress.difficulty,
        due=_ensure_utc(progress.due),
        last_review=_ensure_utc(progress.last_review) if progress.last_review else None,
    )


def _interleave_cards(
    cards: list[QueueCard],
    *,
    max_run: int = MAX_CONSECUTIVE_SAME_TYPE,
    prefix_types: list[str] | None = None,
) -> list[QueueCard]:
    """Ensure at most max_run consecutive cards share the same item_type when alternatives exist."""
    remaining = list(cards)
    ordered: list[QueueCard] = []
    history_types: list[str] = list(prefix_types or [])

    while remaining:
        if len(history_types) >= max_run and all(
            history_types[-i] == history_types[-1]
            for i in range(1, max_run + 1)
        ):
            blocked_type = history_types[-1]
            pick_idx = next(
                (idx for idx, c in enumerate(remaining) if c.item.item_type != blocked_type),
                0,
            )
        else:
            pick_idx = 0
        chosen = remaining.pop(pick_idx)
        ordered.append(chosen)
        history_types.append(chosen.item.item_type)

    return ordered


def _update_streak(locked_user: User, today_ist) -> None:
    now_approx = datetime.combine(today_ist, time(12, 0), tzinfo=IST_TZ).astimezone(dt_timezone.utc)
    record_study_activity(locked_user, now_approx)


@transaction.atomic
def review_item(
    *,
    user: User,
    item: VocabItem,
    rating: int,
    reaction_ms: int,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Apply FSRS scheduling, speed gate, leech tracking, ReviewLog, and streak update."""
    if not item.is_active:
        raise ValidationError({"item_id": ["Cannot review an inactive vocabulary item."]})

    if rating not in (1, 2, 3, 4):
        raise ValidationError({"rating": ["Rating must be an integer between 1 and 4."]})

    now_utc = _ensure_utc(now)
    _, _, today_ist = _ist_day_bounds(now_utc)
    clamped_ms = clamp_reaction_ms(reaction_ms)

    speed_gate_applied = False
    effective_rating = rating
    if rating == Rating.Easy.value and clamped_ms > SPEED_GATE_THRESHOLD_MS:
        effective_rating = Rating.Good.value
        speed_gate_applied = True

    pref = _get_user_preference(user)
    scheduler = _build_scheduler(pref.desired_retention)

    locked_user = User.objects.select_for_update().get(pk=user.pk)
    progress, created = UserItemProgress.objects.select_for_update().get_or_create(
        user=locked_user,
        item=item,
        defaults={
            "state": State.Learning.value,
            "step": 0,
            "due": now_utc,
        },
    )

    is_first_review = created or progress.last_review is None
    if is_first_review:
        card = Card(due=now_utc)
        state_before = State.Learning.value
        stability_before = None
        elapsed_days = 0
        if progress.first_reviewed_at is None:
            progress.first_reviewed_at = now_utc
    else:
        card = _card_from_progress(progress)
        state_before = progress.state
        stability_before = progress.stability
        elapsed_days = max(0, (now_utc.date() - _ensure_utc(progress.last_review).date()).days)

    updated_card, _fsrs_log = scheduler.review_card(
        card=card,
        rating=Rating(effective_rating),
        review_datetime=now_utc,
        review_duration=clamped_ms,
    )

    scheduled_days = max(0, (updated_card.due.date() - now_utc.date()).days)

    old_reps = progress.reps
    new_reps = old_reps + 1
    progress.reps = new_reps
    progress.avg_reaction_ms = ((progress.avg_reaction_ms * old_reps) + clamped_ms) // new_reps

    if effective_rating == Rating.Again.value and state_before == State.Review.value:
        progress.lapses += 1
    if progress.lapses >= LEECH_LAPSE_THRESHOLD:
        progress.is_leech = True

    progress.card_id = updated_card.card_id
    progress.state = updated_card.state.value
    progress.step = updated_card.step
    progress.stability = updated_card.stability
    progress.difficulty = updated_card.difficulty
    progress.due = updated_card.due
    progress.last_review = updated_card.last_review or now_utc
    progress.elapsed_days = elapsed_days
    progress.scheduled_days = scheduled_days
    progress.fsrs_card_state = updated_card.to_dict()
    progress.save()

    ReviewLog.objects.create(
        user=locked_user,
        item=item,
        rating=effective_rating,
        reaction_ms=clamped_ms,
        state_before=state_before,
        state_after=progress.state,
        stability_before=stability_before,
        stability_after=progress.stability,
        scheduled_days=scheduled_days,
        speed_gate_applied=speed_gate_applied,
        source="flashcard",
        reviewed_at=now_utc,
    )

    record_study_activity(locked_user, now_utc)

    return {
        "item_id": item.id,
        "due": progress.due,
        "scheduled_days": scheduled_days,
        "state": progress.state,
        "state_label": progress.get_state_display(),
        "speed_gate_applied": speed_gate_applied,
        "is_leech": progress.is_leech,
        "lapses": progress.lapses,
        "reps": progress.reps,
        "streak": {
            "current": locked_user.current_streak,
            "longest": locked_user.longest_streak,
            "last_study_date": locked_user.last_study_date,
        },
    }


def _dedupe_queue_cards(
    cards: list[QueueCard],
    seen_norms: set[str] | None = None,
) -> list[QueueCard]:
    """Ensure a study queue never emits two items with the same normalized headword."""
    seen = seen_norms if seen_norms is not None else set()
    unique: list[QueueCard] = []
    for card in cards:
        norm = normalize_headword(card.item.headword)
        if norm and norm in seen:
            continue
        if norm:
            seen.add(norm)
        unique.append(card)
    return unique


def _new_remaining_today(user: User, pref: UserPreference, now_utc: datetime) -> int:
    day_start_utc, day_end_utc, _ = _ist_day_bounds(now_utc)
    first_reviewed_today = UserItemProgress.objects.filter(
        user=user,
        first_reviewed_at__gte=day_start_utc,
        first_reviewed_at__lt=day_end_utc,
    ).count()
    return max(0, pref.daily_new_limit - first_reviewed_today)


def build_queue(
    user: User,
    *,
    now: datetime | None = None,
    limit: int = 50,
    mode: str | None = None,
) -> StudyQueueResult:
    """Build interleaved daily queue (normal, leech rehab, or bookmarked)."""
    now_utc = _ensure_utc(now)
    pref = _get_user_preference(user)
    capped_limit = max(1, min(100, int(limit)))

    if mode in {"leech", "bookmarked", "weak"}:
        if mode == "leech":
            progress_qs = UserItemProgress.objects.filter(
                learner_visible_vocab_q("item__"),
                user=user,
                item__is_active=True,
                is_leech=True,
            )
            rows = list(
                progress_qs.select_related("item")
                .prefetch_related("item__pyq_tags")
                .order_by("-lapses", "due", "id")[:capped_limit]
            )
            queue_candidates = [
                QueueCard(
                    item=row.item,
                    is_bookmarked=row.is_bookmarked,
                    is_new=(row.last_review is None),
                )
                for row in rows
            ]
        elif mode == "bookmarked":
            rows = list(
                UserItemProgress.objects.filter(
                    learner_visible_vocab_q("item__"),
                    user=user,
                    item__is_active=True,
                    is_bookmarked=True,
                )
                .select_related("item")
                .prefetch_related("item__pyq_tags")
                .order_by("-lapses", "due", "id")[:capped_limit]
            )
            queue_candidates = [
                QueueCard(
                    item=row.item,
                    is_bookmarked=row.is_bookmarked,
                    is_new=(row.last_review is None),
                )
                for row in rows
            ]
        else:
            weak_ids = get_weak_item_ids(user)
            progress_map = {
                p.item_id: p
                for p in UserItemProgress.objects.filter(
                    user=user, item_id__in=weak_ids
                ).select_related("item")
            }
            weak_items = list(
                VocabItem.objects.filter(
                    learner_visible_vocab_q(),
                    id__in=weak_ids,
                    is_active=True,
                )
                .prefetch_related("pyq_tags")[:capped_limit]
            )
            weak_items.sort(
                key=lambda it: (
                    -(progress_map[it.id].lapses if it.id in progress_map else 0),
                    it.id,
                )
            )
            queue_candidates = [
                QueueCard(
                    item=it,
                    is_bookmarked=bool(progress_map.get(it.id) and progress_map[it.id].is_bookmarked),
                    is_new=(it.id not in progress_map or progress_map[it.id].last_review is None),
                )
                for it in weak_items
            ]

        cards = _interleave_cards(_dedupe_queue_cards(queue_candidates))
        due_count = sum(1 for c in cards if not c.is_new)
        new_count = sum(1 for c in cards if c.is_new)
        return StudyQueueResult(
            due_count=due_count,
            new_remaining_today=_new_remaining_today(user, pref, now_utc),
            new_count=new_count,
            cards=cards,
        )

    due_qs = (
        UserItemProgress.objects.filter(
            learner_visible_vocab_q("item__"),
            user=user,
            item__is_active=True,
            last_review__isnull=False,
            due__lte=now_utc,
        )
        .select_related("item")
        .prefetch_related("item__pyq_tags")
        .order_by("due", "id")
    )
    due_total = due_qs.count()
    due_progress_rows = list(due_qs[:capped_limit])
    seen_norms: set[str] = set()
    due_cards = _interleave_cards(
        _dedupe_queue_cards(
            [
                QueueCard(
                    item=row.item,
                    is_bookmarked=row.is_bookmarked,
                    is_new=False,
                )
                for row in due_progress_rows
            ],
            seen_norms=seen_norms,
        )
    )

    new_remaining = _new_remaining_today(user, pref, now_utc)
    slots_left = max(0, capped_limit - len(due_cards))
    new_fetch_limit = min(new_remaining, slots_left)

    new_cards: list[QueueCard] = []
    if new_fetch_limit > 0:
        reviewed_item_ids = UserItemProgress.objects.filter(
            user=user,
            last_review__isnull=False,
        ).values_list("item_id", flat=True)

        candidate_limit = max(new_fetch_limit * 5, 80)
        candidate_items = list(
            VocabItem.objects.filter(learner_visible_vocab_q(), is_active=True)
            .exclude(id__in=reviewed_item_ids)
            .prefetch_related("pyq_tags")
            .order_by("-frequency_score", "difficulty", "id")[:candidate_limit]
        )

        # Give extra priority to the learner's selected focus tracks & comfort level
        profile, _ = LearnerProfile.objects.get_or_create(
            user=user,
            defaults={"focus_tracks": list(DEFAULT_FOCUS_TRACKS)},
        )
        track_to_type = {
            "synonyms": VocabItem.ItemType.SYNONYM,
            "antonyms": VocabItem.ItemType.ANTONYM,
            "idioms": VocabItem.ItemType.IDIOM,
            "ows": VocabItem.ItemType.OWS,
        }
        focus_types = {track_to_type[t] for t in profile.get_focus_tracks() if t in track_to_type}
        if 0 < len(focus_types) < 4:
            target_diff = (
                1
                if profile.current_level == LearnerProfile.CurrentLevel.BEGINNER
                else 4
                if profile.current_level == LearnerProfile.CurrentLevel.ADVANCED
                else 2
            )
            candidate_items.sort(
                key=lambda it: (
                    0 if it.item_type in focus_types else 1,
                    abs(int(it.difficulty or 2) - target_diff),
                    -float(it.frequency_score or 0),
                    it.id,
                )
            )

        due_tail_types = [c.item.item_type for c in due_cards[-MAX_CONSECUTIVE_SAME_TYPE:]]
        interleaved_candidates = _interleave_cards(
            _dedupe_queue_cards(
                [
                    QueueCard(item=it, is_bookmarked=False, is_new=True)
                    for it in candidate_items
                ],
                seen_norms=seen_norms,
            ),
            prefix_types=due_tail_types,
        )[:new_fetch_limit]

        bookmarked_ids = set(
            UserItemProgress.objects.filter(
                user=user,
                item_id__in=[qc.item.id for qc in interleaved_candidates],
                is_bookmarked=True,
            ).values_list("item_id", flat=True)
        )

        new_cards = [
            QueueCard(
                item=qc.item,
                is_bookmarked=(qc.item.id in bookmarked_ids),
                is_new=True,
            )
            for qc in interleaved_candidates
        ]

    return StudyQueueResult(
        due_count=due_total,
        new_remaining_today=new_remaining,
        new_count=len(new_cards),
        cards=due_cards + new_cards,
    )


def get_study_summary(user: User, *, now: datetime | None = None) -> dict[str, Any]:
    """Return lightweight dashboard counts for the authenticated learner."""
    now_utc = _ensure_utc(now)
    pref = _get_user_preference(user)
    day_start_utc, day_end_utc, _ = _ist_day_bounds(now_utc)

    due_count = UserItemProgress.objects.filter(
        learner_visible_vocab_q("item__"),
        user=user,
        item__is_active=True,
        last_review__isnull=False,
        due__lte=now_utc,
    ).count()

    new_remaining_today = _new_remaining_today(user, pref, now_utc)

    reviewed_today = ReviewLog.objects.filter(
        user=user,
        reviewed_at__gte=day_start_utc,
        reviewed_at__lt=day_end_utc,
    ).count()

    total_learned = UserItemProgress.objects.filter(
        user=user,
        last_review__isnull=False,
    ).count()

    return {
        "due_count": due_count,
        "new_remaining_today": new_remaining_today,
        "reviewed_today": reviewed_today,
        "total_learned": total_learned,
        "streak": {
            "current": user.current_streak,
            "longest": user.longest_streak,
            "last_study_date": user.last_study_date,
        },
    }


@transaction.atomic
def toggle_bookmark(user: User, item: VocabItem) -> bool:
    """Toggle is_bookmarked lazily without marking an unseen card as reviewed."""
    progress, _ = UserItemProgress.objects.select_for_update().get_or_create(
        user=user,
        item=item,
        defaults={"state": State.Learning.value, "step": 0},
    )
    progress.is_bookmarked = not progress.is_bookmarked
    progress.save(update_fields=["is_bookmarked", "updated_at"])
    return progress.is_bookmarked


@transaction.atomic
def reset_item_progress(user: User, item: VocabItem) -> bool:
    """Reset FSRS scheduling progress, lapses, and leech flag for a single item."""
    deleted_count, _ = UserItemProgress.objects.filter(user=user, item=item).delete()
    return deleted_count > 0
