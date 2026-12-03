from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Sequence, TypeVar

from django.db.models import Q
from django.shortcuts import get_object_or_404
from django.utils import timezone
from rest_framework.exceptions import ValidationError

from accounts.models import DEFAULT_FOCUS_TRACKS, LearnerProfile, User, UserPreference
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
from vocab.models import VocabItem, WordList, is_item_visible_to_learners, learner_visible_vocab_q
from vocab.services.question_generator import (
    build_question_for_item,
    fetch_bounded_distractor_pool,
)
from vocab.utils import normalize_headword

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
    if not is_item_visible_to_learners(item):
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
    chosen_norms: set[str] = set()

    def _take(bucket_name: str, limit: int) -> None:
        pool = working[bucket_name]
        taken = 0
        while pool and taken < limit and len(chosen) < count:
            candidate = pool.pop(0)
            cid = getattr(candidate, "id", id(candidate))
            if cid in chosen_ids:
                continue
            hw = getattr(candidate, "headword", None)
            norm = normalize_headword(hw) if isinstance(hw, str) and hw else None
            if norm and norm in chosen_norms:
                continue
            chosen.append(candidate)
            chosen_ids.add(cid)
            if norm:
                chosen_norms.add(norm)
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


def _track_eligible_queryset(track: str):
    qs = VocabItem.objects.filter(learner_visible_vocab_q(), is_active=True)
    if track == TRACK_SYNONYMS:
        return qs.filter(
            item_type__in=[VocabItem.ItemType.SYNONYM, VocabItem.ItemType.ANTONYM]
        ).exclude(synonyms=[])
    if track == TRACK_ANTONYMS:
        return qs.filter(
            item_type__in=[VocabItem.ItemType.SYNONYM, VocabItem.ItemType.ANTONYM]
        ).exclude(antonyms=[])
    if track == TRACK_OWS:
        return qs.filter(item_type=VocabItem.ItemType.OWS).exclude(meaning="")
    if track == TRACK_IDIOMS:
        return qs.filter(item_type=VocabItem.ItemType.IDIOM).exclude(meaning="")
    return qs.none()


def _dedupe_pairs_by_headword(
    pairs: Sequence[tuple[VocabItem, str]],
    limit: int,
) -> list[tuple[VocabItem, str]]:
    chosen: list[tuple[VocabItem, str]] = []
    seen_ids: set[int] = set()
    seen_norms: set[str] = set()
    for it, tr in pairs:
        if it.id in seen_ids:
            continue
        norm = normalize_headword(it.headword)
        if norm and norm in seen_norms:
            continue
        seen_ids.add(it.id)
        if norm:
            seen_norms.add(norm)
        chosen.append((it, tr))
        if len(chosen) >= limit:
            break
    return chosen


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
    order_col = "id" if seed is not None else "?"
    exclude_set = {int(x) for x in exclude_ids}

    # Mode 1: Custom User WordList practice (bounded SQL slice)
    if list_id is not None:
        wl = get_object_or_404(WordList, pk=list_id, user=user)
        list_pairs: list[tuple[VocabItem, str]] = []
        for it in wl.items.filter(learner_visible_vocab_q(), is_active=True).order_by("id")[: max(count * 4, 60)]:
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
        chosen_pairs = _dedupe_pairs_by_headword(pool_pairs, count)

        all_progress = {
            (p.item_id, p.track): p
            for p in PracticeProgress.objects.filter(user=user, item_id__in=[p[0].id for p in chosen_pairs])
        }
        distractor_pool = fetch_bounded_distractor_pool(
            [p[0] for p in chosen_pairs], limit=60, seed=seed
        )
        return _persist_practice_pairs(
            user=user,
            pairs=chosen_pairs,
            all_active_items=distractor_pool,
            variety=variety,
            rng=rng,
            progress_by_key=all_progress,
        )

    # Mode 2: Unified Daily Mix across tracks (bounded SQL queries per track + priority IDs)
    if track == TRACK_DAILY:
        all_progress = {
            (p.item_id, p.track): p for p in PracticeProgress.objects.filter(user=user)
        }
        profile, _ = LearnerProfile.objects.get_or_create(
            user=user,
            defaults={"focus_tracks": list(DEFAULT_FOCUS_TRACKS)},
        )
        focus_tracks = profile.get_focus_tracks()
        focus_set = set(focus_tracks)
        current_level = profile.current_level

        now_utc = timezone.now()
        fsrs_due_ids = set(
            UserItemProgress.objects.filter(
                user=user, due__lte=now_utc
            ).values_list("item_id", flat=True)
        )
        mistake_item_ids = {
            item_id for (item_id, _t), prog in all_progress.items() if prog.in_mistake_bank
        }
        priority_id_set = (fsrs_due_ids | mistake_item_ids) - exclude_set

        bounded_items_by_id: dict[int, VocabItem] = {}
        if priority_id_set:
            for it in VocabItem.objects.filter(
                learner_visible_vocab_q(), is_active=True, id__in=sorted(priority_id_set)[:40]
            ).order_by("id"):
                bounded_items_by_id[it.id] = it

        per_type_limit = max(count * 4, 25)
        for itype in (
            VocabItem.ItemType.SYNONYM,
            VocabItem.ItemType.ANTONYM,
            VocabItem.ItemType.OWS,
            VocabItem.ItemType.IDIOM,
        ):
            qs = VocabItem.objects.filter(learner_visible_vocab_q(), is_active=True, item_type=itype)
            if exclude_set:
                qs = qs.exclude(id__in=exclude_set)
            for it in qs.order_by(order_col)[:per_type_limit]:
                bounded_items_by_id[it.id] = it

        if not bounded_items_by_id and exclude_set:
            for it in VocabItem.objects.filter(learner_visible_vocab_q(), is_active=True).order_by(order_col)[:30]:
                bounded_items_by_id[it.id] = it

        candidates: list[tuple[VocabItem, str]] = []
        for it in bounded_items_by_id.values():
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
        priority_pairs.sort(key=lambda pair: 0 if pair[1] in focus_set else 1)
        due_pairs.sort(key=lambda pair: 0 if pair[1] in focus_set else 1)

        def _level_distance(item: VocabItem) -> int:
            diff = int(getattr(item, "difficulty", 2) or 2)
            if current_level == LearnerProfile.CurrentLevel.BEGINNER:
                return abs(diff - 1)
            if current_level == LearnerProfile.CurrentLevel.ADVANCED:
                return abs(diff - 4)
            return abs(diff - 2)

        for track_key in by_track:
            rng.shuffle(by_track[track_key])
            by_track[track_key].sort(key=lambda pair: _level_distance(pair[0]))

        chosen_pairs: list[tuple[VocabItem, str]] = []
        seen_ids: set[int] = set()
        seen_norms: set[str] = set()

        def _append_pair(pair: tuple[VocabItem, str]) -> bool:
            norm = normalize_headword(pair[0].headword)
            if pair[0].id in seen_ids or (norm and norm in seen_norms):
                return False
            seen_ids.add(pair[0].id)
            if norm:
                seen_norms.add(norm)
            chosen_pairs.append(pair)
            return True

        for pair in priority_pairs[:2]:
            if len(chosen_pairs) < count:
                _append_pair(pair)
        for pair in due_pairs[:2]:
            if len(chosen_pairs) < count:
                _append_pair(pair)

        ordered_focus = [t for t in VALID_TRACKS if t in focus_set]
        ordered_other = [t for t in VALID_TRACKS if t not in focus_set]
        weighted_cycle = (ordered_focus * 3 + ordered_other) if ordered_other else list(VALID_TRACKS)

        track_cursor = {t: 0 for t in VALID_TRACKS}
        progressed = True
        while len(chosen_pairs) < count and progressed:
            progressed = False
            for t in weighted_cycle:
                if len(chosen_pairs) >= count:
                    break
                pool = by_track.get(t, [])
                while track_cursor[t] < len(pool):
                    candidate = pool[track_cursor[t]]
                    track_cursor[t] += 1
                    if _append_pair(candidate):
                        progressed = True
                        break

        for pair in priority_pairs + due_pairs:
            if len(chosen_pairs) >= count:
                break
            _append_pair(pair)

        distractor_pool = fetch_bounded_distractor_pool(
            [p[0] for p in chosen_pairs], limit=60, seed=seed
        )
        return _persist_practice_pairs(
            user=user,
            pairs=chosen_pairs,
            all_active_items=distractor_pool,
            variety=variety,
            rng=rng,
            progress_by_key=all_progress,
        )

    # Mode 3: Single category track (bounded SQL count + bounded per-bucket fetch)
    track_qs = _track_eligible_queryset(track)
    total_track_count = track_qs.count()

    if total_track_count < MIN_POOL_SIZE:
        need = MIN_POOL_SIZE - total_track_count
        raise ValidationError(
            {
                "track": [
                    f"Not enough items in '{track}' track: need {need} more active item(s) "
                    f"(minimum {MIN_POOL_SIZE} required)."
                ]
            }
        )

    eligible_qs = track_qs.exclude(id__in=exclude_set) if exclude_set else track_qs
    eligible_count = eligible_qs.count()

    progress_by_item = {
        p.item_id: p
        for p in PracticeProgress.objects.filter(user=user, track=track)
    }

    mistake_ids = [
        iid
        for iid, p in progress_by_item.items()
        if p.attempts > 0 and p.in_mistake_bank and iid not in exclude_set
    ]
    low_mastery_ids = [
        iid
        for iid, p in progress_by_item.items()
        if p.attempts > 0 and not p.in_mistake_bank and p.mastery_level <= 2 and iid not in exclude_set
    ]
    mastered_ids = [
        iid
        for iid, p in progress_by_item.items()
        if p.attempts > 0 and not p.in_mistake_bank and p.mastery_level > 2 and iid not in exclude_set
    ]
    seen_progress_ids = {iid for iid, p in progress_by_item.items() if p.attempts > 0}

    mistake_bucket = (
        [
            it
            for it in eligible_qs.filter(id__in=mistake_ids).order_by(order_col)[: max(count * 4, 40)]
            if is_item_eligible_for_track(it, track)
        ]
        if mistake_ids
        else []
    )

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
        selected_items: list[VocabItem] = []
        seen_norms: set[str] = set()
        for it in mistake_bucket:
            norm = normalize_headword(it.headword)
            if norm and norm in seen_norms:
                continue
            if norm:
                seen_norms.add(norm)
            selected_items.append(it)
            if len(selected_items) >= count:
                break
    else:
        if total_track_count < count:
            need = count - total_track_count
            raise ValidationError(
                {
                    "count": [
                        f"Not enough items in '{track}' track: need {need} more item(s) "
                        f"for a batch of {count}."
                    ]
                }
            )
        if eligible_count < count:
            need = count - eligible_count
            raise ValidationError(
                {
                    "exclude_ids": [
                        f"Only {eligible_count} item(s) left in '{track}' after exclusions; "
                        f"need {need} more item(s) or reduce exclude_ids."
                    ]
                }
            )

        min_dt = ensure_utc(datetime(1970, 1, 1))
        low_mastery_items = (
            [
                it
                for it in eligible_qs.filter(id__in=low_mastery_ids).order_by("id")[: max(count * 4, 40)]
                if is_item_eligible_for_track(it, track)
            ]
            if low_mastery_ids
            else []
        )
        low_mastery_items.sort(
            key=lambda it: (
                progress_by_item[it.id].last_seen_at or min_dt,
                progress_by_item[it.id].mastery_level,
                it.id,
            )
        )
        mastered_bucket = (
            [
                it
                for it in eligible_qs.filter(id__in=mastered_ids).order_by(order_col)[: max(count * 4, 30)]
                if is_item_eligible_for_track(it, track)
            ]
            if mastered_ids
            else []
        )
        unseen_qs = (
            eligible_qs.exclude(id__in=seen_progress_ids)
            if seen_progress_ids
            else eligible_qs
        )
        unseen_bucket = [
            it
            for it in unseen_qs.order_by(order_col)[: max(count * 6, 60)]
            if is_item_eligible_for_track(it, track)
        ]

        selected_items = select_from_buckets(
            {
                "mistake_bank": mistake_bucket,
                "unseen": unseen_bucket,
                "low_mastery": low_mastery_items,
                "mastered": mastered_bucket,
            },
            count,
            rng,
        )

    progress_by_key = {(item_id, track): p for item_id, p in progress_by_item.items()}
    distractor_pool = fetch_bounded_distractor_pool(selected_items, limit=60, seed=seed)
    return _persist_practice_pairs(
        user=user,
        pairs=[(item, track) for item in selected_items],
        all_active_items=distractor_pool,
        variety=variety,
        rng=rng,
        progress_by_key=progress_by_key,
    )


def compute_track_summaries(user: User) -> list[dict[str, Any]]:
    """Compute per-track stats (total, seen, mastered, mistakes, accuracy, can_start) cleanly."""
    active_items = list(VocabItem.objects.filter(learner_visible_vocab_q(), is_active=True).order_by("id"))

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
    profile, _ = LearnerProfile.objects.get_or_create(
        user=user,
        defaults={"focus_tracks": list(DEFAULT_FOCUS_TRACKS)},
    )
    focus_tracks = profile.get_focus_tracks()
    focus_set = set(focus_tracks)

    tracks = compute_track_summaries(user)
    for track_row in tracks:
        track_row["is_focus"] = track_row["track"] in focus_set
    mistakes_total = sum(t["mistakes_count"] for t in tracks)

    total_vocab_items = sum(t["total_items"] for t in tracks)
    total_seen_items = sum(t["seen_items"] for t in tracks)
    total_mastered_items = sum(t["mastered_items"] for t in tracks)
    remaining_to_master = max(0, total_vocab_items - total_mastered_items)
    unseen_items = max(0, total_vocab_items - total_seen_items)
    completion_pct = (
        round((total_mastered_items / total_vocab_items) * 100, 1)
        if total_vocab_items > 0
        else 0.0
    )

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
    visible_active_qs = VocabItem.objects.filter(learner_visible_vocab_q(), is_active=True)
    active_count = visible_active_qs.count()
    wotd_data = None
    if active_count > 0:
        digest = hashlib.sha256(today_iso.encode("utf-8")).hexdigest()
        idx = int(digest, 16) % active_count
        wotd = visible_active_qs.order_by("id")[idx]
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

    # Suggest track: prioritize user's focus tracks, then mistakes, then lowest seen ratio
    startable = [t for t in tracks if t["can_start"]]
    if startable:
        focus_startable = [t for t in startable if t["track"] in focus_set]
        pool_for_suggestion = focus_startable if focus_startable else startable
        with_mistakes = [t for t in pool_for_suggestion if t["mistakes_count"] > 0]
        if with_mistakes:
            suggested = max(with_mistakes, key=lambda t: t["mistakes_count"])["track"]
        else:
            suggested = min(
                pool_for_suggestion,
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
        "focus_tracks": focus_tracks,
        "learning_reason": profile.learning_reason,
        "current_level": profile.current_level,
        "overall_progress": {
            "total_items": total_vocab_items,
            "seen_items": total_seen_items,
            "mastered_items": total_mastered_items,
            "remaining_to_master": remaining_to_master,
            "unseen_items": unseen_items,
            "completion_pct": completion_pct,
        },
    }
