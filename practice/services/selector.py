from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Sequence, TypeVar

from django.shortcuts import get_object_or_404
from django.utils import timezone
from rest_framework.exceptions import ValidationError

from accounts.models import User, UserPreference
from practice.constants import (
    ACCURACY_WINDOW,
    BUCKET_WEIGHTS,
    DEFAULT_BATCH_COUNT,
    MAX_BATCH_COUNT,
    MIN_POOL_SIZE,
    TRACK_ANTONYMS,
    TRACK_DAILY,
    TRACK_IDIOMS,
    TRACK_OWS,
    TRACK_SYNONYMS,
    VALID_NEXT_TRACKS,
    VALID_TRACKS,
    compute_level_info,
)
from practice.models import PracticeProgress, PracticeQuestion
from study.models import UserItemProgress
from study.services.streak import IST_TZ, ensure_utc, ist_day_bounds
from vocab.models import VocabItem, WordList
from vocab.services.question_generator import build_question_for_item

T = TypeVar("T")

QUESTION_TYPE_BY_TRACK = {
    TRACK_SYNONYMS: PracticeQuestion.QuestionType.FIND_SYNONYM,
    TRACK_ANTONYMS: PracticeQuestion.QuestionType.FIND_ANTONYM,
    TRACK_OWS: PracticeQuestion.QuestionType.OWS_WORD,
    TRACK_IDIOMS: PracticeQuestion.QuestionType.IDIOM_MEANING,
}

TRACK_LABELS = {
    TRACK_SYNONYMS: "Synonyms",
    TRACK_ANTONYMS: "Antonyms",
    TRACK_OWS: "One-Word Substitutions",
    TRACK_IDIOMS: "Idioms & Phrases",
}


def is_item_eligible_for_track(item: VocabItem, track: str) -> bool:
    if not item.is_active:
        return False
    if track == TRACK_SYNONYMS:
        return item.item_type in {
            VocabItem.ItemType.SYNONYM,
            VocabItem.ItemType.ANTONYM,
        } and any(s.strip() for s in (item.synonyms or []))
    if track == TRACK_ANTONYMS:
        return item.item_type in {
            VocabItem.ItemType.SYNONYM,
            VocabItem.ItemType.ANTONYM,
        } and any(a.strip() for a in (item.antonyms or []))
    if track == TRACK_OWS:
        return item.item_type == VocabItem.ItemType.OWS and bool(item.meaning.strip())
    if track == TRACK_IDIOMS:
        return item.item_type == VocabItem.ItemType.IDIOM and bool(item.meaning.strip())
    return False


def _largest_remainder_quotas(count: int, weights: Sequence[tuple[str, float]]) -> dict[str, int]:
    total_w = sum(w for _, w in weights)
    if total_w <= 0:
        return {name: 0 for name, _ in weights}
    raw = [(name, (count * w) / total_w) for name, w in weights]
    floors = {name: int(val) for name, val in raw}
    remainder = count - sum(floors.values())
    ranked = sorted(raw, key=lambda pair: (pair[1] - int(pair[1])), reverse=True)
    for name, _ in ranked[:remainder]:
        floors[name] += 1
    return floors


def select_from_buckets(
    buckets: dict[str, list[T]],
    count: int,
    rng: random.Random,
) -> list[T]:
    """Select `count` unique items respecting 40/25/25/10 weights, redistributing empty buckets."""
    # Shuffle random buckets (keep low_mastery ordered least-recently-seen first)
    working: dict[str, list[T]] = {}
    for name, _ in BUCKET_WEIGHTS:
        items = list(buckets.get(name, []))
        if name != "low_mastery":
            rng.shuffle(items)
        working[name] = items

    quotas = _largest_remainder_quotas(count, BUCKET_WEIGHTS)
    chosen: list[T] = []
    chosen_ids: set[int] = set()

    def _take(bucket_name: str, limit: int) -> None:
        pool = working[bucket_name]
        taken = 0
        while pool and taken < limit and len(chosen) < count:
            candidate = pool.pop(0)
            cid = getattr(candidate, "id", id(candidate))
            if cid in chosen_ids:
                continue
            chosen.append(candidate)
            chosen_ids.add(cid)
            taken += 1

    # Pass 1: primary weighted quotas
    for name, _ in BUCKET_WEIGHTS:
        _take(name, quotas[name])

    # Pass 2: redistribute leftover capacity proportionally across remaining non-empty buckets
    while len(chosen) < count:
        active_weights = [(name, w) for name, w in BUCKET_WEIGHTS if working[name]]
        if not active_weights:
            break
        remaining_needed = count - len(chosen)
        extra_quotas = _largest_remainder_quotas(remaining_needed, active_weights)
        progressed = False
        for name, _ in active_weights:
            before = len(chosen)
            _take(name, max(1, extra_quotas[name]))
            if len(chosen) > before:
                progressed = True
        if not progressed:
            break

    return chosen


def _default_track_for_item(item: VocabItem) -> str | None:
    if item.item_type == VocabItem.ItemType.OWS and is_item_eligible_for_track(item, TRACK_OWS):
        return TRACK_OWS
    if item.item_type == VocabItem.ItemType.IDIOM and is_item_eligible_for_track(item, TRACK_IDIOMS):
        return TRACK_IDIOMS
    if item.item_type == VocabItem.ItemType.ANTONYM:
        if is_item_eligible_for_track(item, TRACK_ANTONYMS):
            return TRACK_ANTONYMS
        if is_item_eligible_for_track(item, TRACK_SYNONYMS):
            return TRACK_SYNONYMS
    if item.item_type == VocabItem.ItemType.SYNONYM:
        if is_item_eligible_for_track(item, TRACK_SYNONYMS):
            return TRACK_SYNONYMS
        if is_item_eligible_for_track(item, TRACK_ANTONYMS):
            return TRACK_ANTONYMS
    return None


def _pick_variety_qtype(
    *,
    item_track: str,
    pos: int,
    variety: bool,
) -> str:
    chosen_qtype = QUESTION_TYPE_BY_TRACK[item_track]
    if variety:
        if item_track in {TRACK_SYNONYMS, TRACK_ANTONYMS}:
            if pos % 5 == 2:
                chosen_qtype = PracticeQuestion.QuestionType.FILL_BLANK
            elif pos % 5 == 4:
                chosen_qtype = PracticeQuestion.QuestionType.ODD_ONE_OUT
        elif pos % 3 == 2:
            chosen_qtype = PracticeQuestion.QuestionType.FILL_BLANK
    return chosen_qtype


def _persist_practice_pairs(
    *,
    user: User,
    pairs: Sequence[tuple[VocabItem, str]],
    all_active_items: Sequence[VocabItem],
    variety: bool,
    rng: random.Random,
    progress_by_key: dict[tuple[int, str], PracticeProgress],
) -> list[PracticeQuestion]:
    generated = [
        (
            item_track,
            build_question_for_item(
                position=pos,
                item=item,
                question_type=_pick_variety_qtype(
                    item_track=item_track, pos=pos, variety=variety
                ),
                all_active_items=all_active_items,
                rng=rng,
                prompt_style="practice",
            ),
        )
        for pos, (item, item_track) in enumerate(pairs, start=1)
    ]
    return PracticeQuestion.objects.bulk_create(
        [
            PracticeQuestion(
                user=user,
                item=gq.item,
                track=item_track,
                question_type=gq.question_type,
                prompt=gq.prompt,
                options=gq.options,
                correct_index=gq.correct_index,
                distractor_notes=gq.distractor_notes,
                was_mistake_bank=bool(
                    progress_by_key.get((gq.item.id, item_track))
                    and progress_by_key[(gq.item.id, item_track)].in_mistake_bank
                ),
            )
            for item_track, gq in generated
        ]
    )


def generate_practice_batch(
    *,
    user: User,
    track: str,
    count: int = DEFAULT_BATCH_COUNT,
    exclude_ids: Sequence[int] = (),
    mistakes_only: bool = False,
    variety: bool = False,
    list_id: int | None = None,
    seed: int | None = None,
) -> list[PracticeQuestion]:
    """Select adaptive items for `track` (or `daily` / `list_id`), generate MCQs, and persist them."""
    if track not in VALID_NEXT_TRACKS:
        raise ValidationError({"track": [f"Track must be one of {list(VALID_NEXT_TRACKS)}."]})

    if count < 1 or count > MAX_BATCH_COUNT:
        raise ValidationError({"count": [f"count must be between 1 and {MAX_BATCH_COUNT}."]})

    rng = random.Random(seed)
    all_active_items = list(VocabItem.objects.filter(is_active=True).order_by("id"))
    exclude_set = {int(x) for x in exclude_ids}

    # Mode 1: Custom User WordList practice
    if list_id is not None:
        wl = get_object_or_404(WordList, pk=list_id, user=user)
        list_pairs: list[tuple[VocabItem, str]] = []
        for it in wl.items.filter(is_active=True).order_by("id"):
            item_track = _default_track_for_item(it)
            if item_track is not None:
                list_pairs.append((it, item_track))

        if not list_pairs:
            raise ValidationError(
                {"list_id": ["Add at least 1 word to this list before practicing."]}
            )

        filtered = [pair for pair in list_pairs if pair[0].id not in exclude_set]
        pool_pairs = filtered if filtered else list_pairs
        rng.shuffle(pool_pairs)
        chosen_pairs = pool_pairs[: min(count, len(pool_pairs))]

        all_progress = {
            (p.item_id, p.track): p
            for p in PracticeProgress.objects.filter(user=user, item_id__in=[p[0].id for p in chosen_pairs])
        }
        return _persist_practice_pairs(
            user=user,
            pairs=chosen_pairs,
            all_active_items=all_active_items,
            variety=variety,
            rng=rng,
            progress_by_key=all_progress,
        )

    # Mode 2: Unified Daily Mix across tracks (FSRS due + Mistake Bank + diverse tracks)
    if track == TRACK_DAILY:
        all_progress = {
            (p.item_id, p.track): p for p in PracticeProgress.objects.filter(user=user)
        }
        now_utc = timezone.now()
        fsrs_due_ids = set(
            UserItemProgress.objects.filter(
                user=user, due__lte=now_utc
            ).values_list("item_id", flat=True)
        )

        # Verify overall playable items exist
        candidates: list[tuple[VocabItem, str]] = []
        for it in all_active_items:
            if it.id in exclude_set:
                continue
            item_track = _default_track_for_item(it)
            if item_track is not None:
                candidates.append((it, item_track))

        if not candidates:
            for it in all_active_items:
                item_track = _default_track_for_item(it)
                if item_track is not None:
                    candidates.append((it, item_track))

        if len(candidates) < MIN_POOL_SIZE:
            raise ValidationError(
                {"track": [f"Need at least {MIN_POOL_SIZE} active words across categories for Daily Mix."]}
            )

        priority_pairs: list[tuple[VocabItem, str]] = []
        due_pairs: list[tuple[VocabItem, str]] = []
        by_track: dict[str, list[tuple[VocabItem, str]]] = defaultdict(list)

        for it, item_track in candidates:
            prog = all_progress.get((it.id, item_track))
            if prog and prog.in_mistake_bank:
                priority_pairs.append((it, item_track))
            elif it.id in fsrs_due_ids:
                due_pairs.append((it, item_track))
            else:
                by_track[item_track].append((it, item_track))

        rng.shuffle(priority_pairs)
        rng.shuffle(due_pairs)
        for track_key in by_track:
            rng.shuffle(by_track[track_key])

        chosen_pairs: list[tuple[VocabItem, str]] = []
        seen_ids: set[int] = set()

        def _append_pair(pair: tuple[VocabItem, str]) -> bool:
            if pair[0].id in seen_ids:
                return False
            seen_ids.add(pair[0].id)
            chosen_pairs.append(pair)
            return True

        # Up to 2 Mistake Bank + up to 2 FSRS due items first
        for pair in priority_pairs[:2]:
            if len(chosen_pairs) < count:
                _append_pair(pair)
        for pair in due_pairs[:2]:
            if len(chosen_pairs) < count:
                _append_pair(pair)

        # Round-robin across all 4 tracks for genuine daily variety
        track_cursor = {t: 0 for t in VALID_TRACKS}
        progressed = True
        while len(chosen_pairs) < count and progressed:
            progressed = False
            for t in VALID_TRACKS:
                if len(chosen_pairs) >= count:
                    break
                pool = by_track.get(t, [])
                while track_cursor[t] < len(pool):
                    candidate = pool[track_cursor[t]]
                    track_cursor[t] += 1
                    if _append_pair(candidate):
                        progressed = True
                        break

        # Top up with any remaining due/mistake items if needed
        for pair in priority_pairs + due_pairs:
            if len(chosen_pairs) >= count:
                break
            _append_pair(pair)

        return _persist_practice_pairs(
            user=user,
            pairs=chosen_pairs,
            all_active_items=all_active_items,
            variety=variety,
            rng=rng,
            progress_by_key=all_progress,
        )

    # Mode 3: Single category track (existing behavior preserved)
    track_pool = [it for it in all_active_items if is_item_eligible_for_track(it, track)]

    if len(track_pool) < MIN_POOL_SIZE:
        need = MIN_POOL_SIZE - len(track_pool)
        raise ValidationError(
            {
                "track": [
                    f"Not enough items in '{track}' track: need {need} more active item(s) "
                    f"(minimum {MIN_POOL_SIZE} required)."
                ]
            }
        )

    exclude_set = {int(x) for x in exclude_ids}
    eligible = [it for it in track_pool if it.id not in exclude_set]

    progress_by_item = {
        p.item_id: p
        for p in PracticeProgress.objects.filter(user=user, track=track)
    }

    mistake_bucket: list[VocabItem] = []
    unseen_bucket: list[VocabItem] = []
    low_mastery_rows: list[tuple[datetime, int, VocabItem]] = []
    mastered_bucket: list[VocabItem] = []

    min_dt = ensure_utc(datetime(1970, 1, 1))
    for item in eligible:
        prog = progress_by_item.get(item.id)
        if prog is None or prog.attempts == 0:
            unseen_bucket.append(item)
        elif prog.in_mistake_bank:
            mistake_bucket.append(item)
        elif prog.mastery_level <= 2:
            low_mastery_rows.append((prog.last_seen_at or min_dt, prog.mastery_level, item))
        else:
            mastered_bucket.append(item)

    low_mastery_rows.sort(key=lambda row: (row[0], row[1], row[2].id))
    low_mastery_bucket = [row[2] for row in low_mastery_rows]

    if mistakes_only:
        if not mistake_bucket:
            raise ValidationError(
                {
                    "mistakes_only": [
                        f"No Mistake Bank items remaining in '{track}' outside exclude_ids."
                    ]
                }
            )
        rng.shuffle(mistake_bucket)
        selected_items = mistake_bucket[: min(count, len(mistake_bucket))]
    else:
        if len(track_pool) < count:
            need = count - len(track_pool)
            raise ValidationError(
                {
                    "count": [
                        f"Not enough items in '{track}' track: need {need} more item(s) "
                        f"for a batch of {count}."
                    ]
                }
            )
        if len(eligible) < count:
            need = count - len(eligible)
            raise ValidationError(
                {
                    "exclude_ids": [
                        f"Only {len(eligible)} item(s) left in '{track}' after exclusions; "
                        f"need {need} more item(s) or reduce exclude_ids."
                    ]
                }
            )

        selected_items = select_from_buckets(
            {
                "mistake_bank": mistake_bucket,
                "unseen": unseen_bucket,
                "low_mastery": low_mastery_bucket,
                "mastered": mastered_bucket,
            },
            count,
            rng,
        )

    progress_by_key = {(item_id, track): p for item_id, p in progress_by_item.items()}
    return _persist_practice_pairs(
        user=user,
        pairs=[(item, track) for item in selected_items],
        all_active_items=all_active_items,
        variety=variety,
        rng=rng,
        progress_by_key=progress_by_key,
    )


def compute_track_summaries(user: User) -> list[dict[str, Any]]:
    """Compute per-track stats (total, seen, mastered, mistakes, accuracy, can_start) cleanly."""
    active_items = list(VocabItem.objects.filter(is_active=True).order_by("id"))

    eligible_ids_by_track: dict[str, set[int]] = {t: set() for t in VALID_TRACKS}
    for item in active_items:
        for t in VALID_TRACKS:
            if is_item_eligible_for_track(item, t):
                eligible_ids_by_track[t].add(item.id)

    progress_rows = list(
        PracticeProgress.objects.filter(user=user).values(
            "track", "item_id", "mastery_level", "in_mistake_bank", "attempts"
        )
    )
    seen_by_track: dict[str, int] = defaultdict(int)
    mastered_by_track: dict[str, int] = defaultdict(int)
    mistakes_by_track: dict[str, int] = defaultdict(int)

    for row in progress_rows:
        t = row["track"]
        if row["item_id"] not in eligible_ids_by_track.get(t, ()):
            continue
        if row["attempts"] > 0:
            seen_by_track[t] += 1
        if row["mastery_level"] >= 3:
            mastered_by_track[t] += 1
        if row["in_mistake_bank"]:
            mistakes_by_track[t] += 1

    summaries: list[dict[str, Any]] = []
    for t in VALID_TRACKS:
        recent_outcomes = list(
            PracticeQuestion.objects.filter(
                user=user,
                track=t,
                answered_at__isnull=False,
            )
            .order_by("-answered_at", "-id")
            .values_list("is_correct", flat=True)[:ACCURACY_WINDOW]
        )
        ans_count = len(recent_outcomes)
        accuracy = (
            round((sum(1 for ok in recent_outcomes if ok) / ans_count) * 100, 1)
            if ans_count > 0
            else None
        )
        total_items = len(eligible_ids_by_track[t])
        can_start = total_items >= MIN_POOL_SIZE
        min_pool_message = (
            ""
            if can_start
            else f"Add {MIN_POOL_SIZE - total_items} more {TRACK_LABELS[t]} item(s) to unlock practice (minimum {MIN_POOL_SIZE})."
        )
        summaries.append(
            {
                "track": t,
                "label": TRACK_LABELS[t],
                "total_items": total_items,
                "seen_items": seen_by_track[t],
                "mastered_items": mastered_by_track[t],
                "mistakes_count": mistakes_by_track[t],
                "accuracy": accuracy,
                "can_start": can_start,
                "min_pool_message": min_pool_message,
            }
        )
    return summaries


def build_practice_home(user: User, *, now: datetime | None = None) -> dict[str, Any]:
    """Assemble Practice Arena home dashboard payload with bounded queries."""
    now_utc = ensure_utc(now)
    _, day_end_utc, today_ist = ist_day_bounds(now_utc)
    week_start_ist = today_ist - timedelta(days=6)
    week_start_utc, _, _ = ist_day_bounds(
        ensure_utc(datetime.combine(week_start_ist, datetime.min.time()))
    )

    pref, _ = UserPreference.objects.get_or_create(user=user)
    tracks = compute_track_summaries(user)
    mistakes_total = sum(t["mistakes_count"] for t in tracks)

    # 7-day IST activity + today_xp in one query
    week_rows = list(
        PracticeQuestion.objects.filter(
            user=user,
            answered_at__isnull=False,
            answered_at__gte=week_start_utc,
            answered_at__lt=day_end_utc,
        ).values_list("answered_at", "xp_awarded")
    )
    xp_by_day: dict[str, int] = defaultdict(int)
    cnt_by_day: dict[str, int] = defaultdict(int)
    for ans_at, xp_val in week_rows:
        d_iso = ensure_utc(ans_at).astimezone(IST_TZ).date().isoformat()
        xp_by_day[d_iso] += int(xp_val)
        cnt_by_day[d_iso] += 1

    today_iso = today_ist.isoformat()
    today_xp = xp_by_day[today_iso]
    week_activity = [
        {
            "date": (week_start_ist + timedelta(days=i)).isoformat(),
            "xp": xp_by_day[(week_start_ist + timedelta(days=i)).isoformat()],
            "answered_count": cnt_by_day[(week_start_ist + timedelta(days=i)).isoformat()],
        }
        for i in range(7)
    ]

    # Deterministic Word of the Day per IST date
    active_count = VocabItem.objects.filter(is_active=True).count()
    wotd_data = None
    if active_count > 0:
        digest = hashlib.sha256(today_iso.encode("utf-8")).hexdigest()
        idx = int(digest, 16) % active_count
        wotd = VocabItem.objects.filter(is_active=True).order_by("id")[idx]
        example_one = (
            wotd.example_sentences[0]
            if wotd.example_sentences
            else wotd.example_sentence
        )
        wotd_data = {
            "id": wotd.id,
            "item_type": wotd.item_type,
            "headword": wotd.headword,
            "meaning": wotd.meaning,
            "emoji": wotd.emoji,
            "simple_explanation": wotd.simple_explanation,
            "example_sentence": example_one,
        }

    # Suggest track: highest mistakes among startable tracks, else lowest seen ratio
    startable = [t for t in tracks if t["can_start"]]
    if startable:
        with_mistakes = [t for t in startable if t["mistakes_count"] > 0]
        if with_mistakes:
            suggested = max(with_mistakes, key=lambda t: t["mistakes_count"])["track"]
        else:
            suggested = min(
                startable,
                key=lambda t: t["seen_items"] / max(1, t["total_items"]),
            )["track"]
    else:
        suggested = TRACK_SYNONYMS

    return {
        "display_name": user.get_display_name(),
        "xp_total": user.xp_total,
        "level": compute_level_info(user.xp_total),
        "daily_goal_xp": pref.daily_goal_xp,
        "today_xp": today_xp,
        "goal_reached": today_xp >= pref.daily_goal_xp,
        "streak": {
            "current": user.current_streak,
            "longest": user.longest_streak,
            "last_study_date": user.last_study_date,
            "freezes": user.streak_freezes,
            "freeze_used_on": user.streak_freeze_used_on,
        },
        "week_activity": week_activity,
        "tracks": tracks,
        "mistakes_total": mistakes_total,
        "word_of_the_day": wotd_data,
        "suggested_next_track": suggested,
    }
