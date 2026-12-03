"""Shared, deterministic (seed-injectable) MCQ generator for Quizzes & Practice Arena."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from rest_framework.exceptions import ValidationError

from vocab.models import VocabItem, learner_visible_vocab_q
from vocab.utils import (
    check_term_list_warnings,
    normalize_headword,
    parse_pos_tokens,
    pos_compatible,
)

DEFAULT_CANDIDATE_POOL_LIMIT = 60


@dataclass
class GeneratedQuestion:
    position: int
    item: VocabItem
    question_type: str
    prompt: str
    options: list[str]
    correct_index: int
    explanation: str
    distractor_notes: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _build_synonym_graph(items: Sequence[VocabItem]) -> dict[str, set[str]]:
    """Build symmetric 1-hop synonym adjacency map over active headwords and synonym lists."""
    graph: dict[str, set[str]] = defaultdict(set)
    for it in items:
        cluster = {
            t.strip().lower()
            for t in [it.headword, *(it.synonyms or ())]
            if t and t.strip()
        }
        if len(cluster) < 2:
            continue
        for term in cluster:
            graph[term].update(cluster)
    return graph


def _build_known_pos_map(items: Sequence[VocabItem]) -> dict[str, set[str]]:
    pos_map: dict[str, set[str]] = defaultdict(set)
    for it in items:
        tokens = parse_pos_tokens(it.part_of_speech)
        if tokens and it.headword.strip():
            pos_map[it.headword.strip().lower()].update(tokens)
    return pos_map


def _two_hop_synonym_closure(
    seed_terms: Iterable[str],
    graph: Mapping[str, set[str]],
) -> set[str]:
    """Return 0-, 1-, and 2-hop synonym terms reachable from `seed_terms`."""
    hop0 = {str(t).strip().lower() for t in seed_terms if t and str(t).strip()}
    hop1 = set(hop0)
    for term in hop0:
        hop1.update(graph.get(term, ()))
    hop2 = set(hop1)
    for term in hop1:
        hop2.update(graph.get(term, ()))
    return hop2


def fetch_bounded_distractor_pool(
    target_items: Sequence[VocabItem],
    *,
    limit: int = DEFAULT_CANDIDATE_POOL_LIMIT,
    seed: int | None = None,
) -> list[VocabItem]:
    """Fetch bounded SQL candidate pools (~`limit` per item_type group) for MCQ distractors."""
    if not target_items:
        return []

    target_list = list(target_items)
    target_ids = [it.id for it in target_list if it.id is not None]
    needed_types: set[str] = {it.item_type for it in target_list}
    if VocabItem.ItemType.SYNONYM in needed_types or VocabItem.ItemType.ANTONYM in needed_types:
        needed_types.update({VocabItem.ItemType.SYNONYM, VocabItem.ItemType.ANTONYM})

    pool_by_id: dict[int, VocabItem] = {it.id: it for it in target_list if it.id is not None}
    order_col = "id" if seed is not None else "?"
    diffs = [int(getattr(it, "difficulty", 2) or 2) for it in target_list]
    min_d = max(1, min(diffs) - 1)
    max_d = min(5, max(diffs) + 1)

    type_groups: list[list[str]] = []
    if needed_types & {VocabItem.ItemType.SYNONYM, VocabItem.ItemType.ANTONYM}:
        type_groups.append([VocabItem.ItemType.SYNONYM, VocabItem.ItemType.ANTONYM])
    if VocabItem.ItemType.OWS in needed_types:
        type_groups.append([VocabItem.ItemType.OWS])
    if VocabItem.ItemType.IDIOM in needed_types:
        type_groups.append([VocabItem.ItemType.IDIOM])

    target_pos_sets = [parse_pos_tokens(it.part_of_speech) for it in target_list if it.part_of_speech]
    single_pos_hint = (
        next(iter(target_pos_sets[0]))
        if target_pos_sets and all(ps == target_pos_sets[0] and len(ps) == 1 for ps in target_pos_sets)
        else ""
    )

    for group in type_groups:
        base_qs = VocabItem.objects.filter(
            learner_visible_vocab_q(),
            is_active=True,
            item_type__in=group,
        ).exclude(
            id__in=target_ids
        )
        band_qs = base_qs.filter(difficulty__gte=min_d, difficulty__lte=max_d)
        picked: list[VocabItem] = []

        # Prefer matching POS inside difficulty band first when all targets share one POS
        if single_pos_hint and group != [VocabItem.ItemType.IDIOM]:
            pos_rows = list(
                band_qs.filter(part_of_speech__icontains=single_pos_hint).order_by(order_col)[
                    :limit
                ]
            )
            for row in pos_rows:
                if row.id not in pool_by_id:
                    pool_by_id[row.id] = row
                picked.append(row)

        if len(picked) < limit:
            remaining = limit - len(picked)
            exclude_extra = target_ids + [r.id for r in picked]
            band_more = list(
                band_qs.exclude(id__in=exclude_extra).order_by(order_col)[:remaining]
            )
            for row in band_more:
                if row.id not in pool_by_id:
                    pool_by_id[row.id] = row
                picked.append(row)

        # Widen outside difficulty band only if pool is still sparse (< 15 candidates)
        if len(picked) < min(15, limit):
            remaining = limit - len(picked)
            exclude_extra = target_ids + [r.id for r in picked]
            wide_more = list(
                base_qs.exclude(id__in=exclude_extra).order_by(order_col)[:remaining]
            )
            for row in wide_more:
                if row.id not in pool_by_id:
                    pool_by_id[row.id] = row
                picked.append(row)

    # Pull bounded overlapping-synonym rows in SQL so 2-hop guard catches cross-item links
    syn_terms = sorted(
        {
            s.strip()
            for it in target_list
            for s in (it.synonyms or ())
            if s and s.strip()
        }
    )
    if syn_terms:
        overlap_rows = list(
            VocabItem.objects.filter(is_active=True, synonyms__overlap=syn_terms[:40])
            .exclude(id__in=list(pool_by_id.keys()))
            .order_by("id")[:30]
        )
        for row in overlap_rows:
            pool_by_id[row.id] = row

    return list(pool_by_id.values())


def _term_is_clean_for_pos(
    term: str,
    *,
    source_item: VocabItem,
    target_pos: str,
    known_pos_map: Mapping[str, set[str]],
) -> bool:
    if not target_pos:
        return True
    target_tokens = parse_pos_tokens(target_pos)
    if not target_tokens:
        return True
    # Reject terms whose known corpus POS conflicts with target POS
    term_low = term.strip().lower()
    if term_low in known_pos_map and not (known_pos_map[term_low] & target_tokens):
        return False
    # Reject terms failing POS/tense/multi-word heuristics under target POS
    warnings = check_term_list_warnings(
        headword=source_item.headword,
        item_type=source_item.item_type,
        part_of_speech=target_pos,
        synonyms=[term],
        antonyms=[],
        known_pos_by_word=known_pos_map,
    )
    return len(warnings) == 0


def _build_word_question(
    *,
    position: int,
    item: VocabItem,
    question_type: str,
    word_pool: Sequence[VocabItem],
    syn_graph: Mapping[str, set[str]],
    known_pos_map: Mapping[str, set[str]],
    rng: random.Random,
    prompt_style: str,
) -> GeneratedQuestion:
    is_syn = question_type == "find_synonym"
    if is_syn:
        prompt = (
            f"Pick the word closest in meaning to {item.headword}"
            if prompt_style == "practice"
            else f"Select the word most similar in meaning to {item.headword}"
        )
        valid_answers = [s.strip() for s in item.synonyms if s.strip()]
        trap_source = [a.strip() for a in item.antonyms if a.strip()]
        trap_kind = "antonym"
    else:
        prompt = (
            f"Pick the word opposite in meaning to {item.headword}"
            if prompt_style == "practice"
            else f"Select the word opposite in meaning to {item.headword}"
        )
        valid_answers = [a.strip() for a in item.antonyms if a.strip()]
        trap_source = [s.strip() for s in item.synonyms if s.strip()]
        trap_kind = "synonym"

    if not valid_answers:
        raise ValidationError(
            {"question_count": [f"Item '{item.headword}' lacks valid answer terms for {question_type}."]}
        )

    correct = rng.choice(valid_answers)
    direct_forbidden = {item.headword.strip().lower()} | {v.lower() for v in valid_answers}

    # Two-hop synonym guard: block direct/indirect synonyms of answer & target sense
    two_hop_seeds = [item.headword, *valid_answers]
    if is_syn:
        two_hop_seeds.extend(item.synonyms or ())
    else:
        two_hop_seeds.extend(item.antonyms or ())
    two_hop_forbidden = direct_forbidden | _two_hop_synonym_closure(two_hop_seeds, syn_graph)

    # Also block any distractor term whose 2-hop synonym closure contains the correct answer or headword
    answer_norm = correct.strip().lower()
    headword_norm = item.headword.strip().lower()
    target_pos = (item.part_of_speech or "").strip()

    distractors: list[str] = []
    used_lower: set[str] = set(direct_forbidden)
    note_by_lower: dict[str, str] = {}

    # At most ONE trap distractor from opposite-polarity list
    trap_candidates = [t for t in trap_source if t.lower() not in used_lower]
    if trap_candidates:
        trap = rng.choice(trap_candidates)
        distractors.append(trap)
        used_lower.add(trap.lower())
        if prompt_style == "practice":
            note_by_lower[trap.lower()] = (
                f"Option '{trap}' is an {trap_kind} of {item.headword}."
                if trap_kind == "antonym"
                else f"Option '{trap}' is a {trap_kind} of {item.headword}."
            )
        else:
            note_by_lower[trap.lower()] = f"SSC Trap: '{trap}' is an {trap_kind} of {item.headword}."

    others = [o for o in word_pool if o.id != item.id]
    rng.shuffle(others)
    others.sort(key=lambda o: abs(o.difficulty - item.difficulty))

    if target_pos:
        same_pos_others = [
            o
            for o in others
            if o.part_of_speech.strip() and pos_compatible(target_pos, o.part_of_speech)
        ]
        fallback_others = [
            o
            for o in others
            if not (o.part_of_speech.strip() and pos_compatible(target_pos, o.part_of_speech))
        ]
    else:
        same_pos_others = others
        fallback_others = []

    def _pick_from_others(candidates: Sequence[VocabItem], *, strict_pos_term: bool) -> None:
        for other in candidates:
            if len(distractors) >= 3:
                break
            other_terms = list(other.synonyms) + list(other.antonyms)
            rng.shuffle(other_terms)
            for term in other_terms:
                clean = term.strip()
                low = clean.lower()
                if not clean or low in used_lower or low in two_hop_forbidden:
                    continue
                # Symmetric 2-hop guard against candidate's own synonym neighborhood
                cand_closure = _two_hop_synonym_closure([low], syn_graph)
                if answer_norm in cand_closure or headword_norm in cand_closure:
                    continue
                if strict_pos_term and not _term_is_clean_for_pos(
                    clean,
                    source_item=other,
                    target_pos=target_pos,
                    known_pos_map=known_pos_map,
                ):
                    continue
                distractors.append(clean)
                used_lower.add(low)
                note_by_lower[low] = (
                    f"Option '{clean}' relates to '{other.headword}' ({other.meaning})."
                    if prompt_style == "practice"
                    else f"'{clean}' relates to '{other.headword}' ({other.meaning})"
                )
                break

    _pick_from_others(same_pos_others, strict_pos_term=bool(target_pos))
    if len(distractors) < 3 and target_pos and same_pos_others:
        # Relax strict term suffix filter within same-POS items before mixing POS
        _pick_from_others(same_pos_others, strict_pos_term=False)
    used_pos_fallback = False
    if len(distractors) < 3 and fallback_others:
        used_pos_fallback = True
        _pick_from_others(fallback_others, strict_pos_term=False)

    if len(distractors) < 3:
        need = 3 - len(distractors)
        raise ValidationError(
            {
                "question_count": [
                    f"Not enough distinct distractors for '{item.headword}' "
                    f"(need {need} more valid word terms across active items)."
                ]
            }
        )

    options = [correct, distractors[0], distractors[1], distractors[2]]
    rng.shuffle(options)
    correct_index = options.index(correct)

    distractor_notes = {
        str(idx): note_by_lower.get(opt.lower(), "Distractor option.")
        for idx, opt in enumerate(options)
        if idx != correct_index
    }
    explanation = f"'{correct}' is the correct answer for '{item.headword}' ({item.meaning})."
    return GeneratedQuestion(
        position=position,
        item=item,
        question_type=question_type,
        prompt=prompt,
        options=options,
        correct_index=correct_index,
        explanation=explanation,
        distractor_notes=distractor_notes,
        metadata={
            "target_pos": target_pos,
            "pos_fallback": used_pos_fallback,
            "two_hop_guard_applied": True,
        },
    )


def _build_ows_question(
    *,
    position: int,
    item: VocabItem,
    ows_pool: Sequence[VocabItem],
    rng: random.Random,
) -> GeneratedQuestion:
    meaning_clean = item.meaning.strip().rstrip(".")
    prompt = f"Which one word means: {meaning_clean}?"
    correct = item.headword.strip()
    used_lower = {correct.lower()}
    own_meaning_low = item.meaning.strip().lower()
    target_pos = (item.part_of_speech or "").strip()

    others = [
        o
        for o in ows_pool
        if o.id != item.id
        and o.headword.strip()
        and o.meaning.strip().lower() != own_meaning_low
    ]
    rng.shuffle(others)

    if target_pos:
        same_pos = [
            o for o in others if o.part_of_speech.strip() and pos_compatible(target_pos, o.part_of_speech)
        ]
        diff_pos = [
            o for o in others if not (o.part_of_speech.strip() and pos_compatible(target_pos, o.part_of_speech))
        ]
        same_pos.sort(key=lambda o: (abs(o.difficulty - item.difficulty) > 1, abs(o.difficulty - item.difficulty)))
        diff_pos.sort(key=lambda o: (abs(o.difficulty - item.difficulty) > 1, abs(o.difficulty - item.difficulty)))
        ordered_groups = [(same_pos, False), (diff_pos, True)]
    else:
        others.sort(key=lambda o: (abs(o.difficulty - item.difficulty) > 1, abs(o.difficulty - item.difficulty)))
        ordered_groups = [(others, False)]

    distractors: list[str] = []
    note_by_lower: dict[str, str] = {}
    used_pos_fallback = False

    for group, is_fallback_group in ordered_groups:
        if len(distractors) >= 3:
            break
        for other in group:
            if len(distractors) >= 3:
                break
            hw = other.headword.strip()
            low = hw.lower()
            if low not in used_lower:
                if is_fallback_group:
                    used_pos_fallback = True
                distractors.append(hw)
                used_lower.add(low)
                note_by_lower[low] = f"Option '{hw}' means: {other.meaning}"

    if len(distractors) < 3:
        need = 4 - (1 + len(distractors))
        raise ValidationError(
            {
                "question_count": [
                    f"Not enough active OWS items for distractors; add at least {need} more OWS item(s)."
                ]
            }
        )

    options = [correct, distractors[0], distractors[1], distractors[2]]
    rng.shuffle(options)
    correct_index = options.index(correct)

    distractor_notes = {
        str(idx): note_by_lower[opt.lower()]
        for idx, opt in enumerate(options)
        if idx != correct_index and opt.lower() in note_by_lower
    }
    explanation = f"'{correct}' means: {item.meaning}"
    return GeneratedQuestion(
        position=position,
        item=item,
        question_type="ows_word",
        prompt=prompt,
        options=options,
        correct_index=correct_index,
        explanation=explanation,
        distractor_notes=distractor_notes,
        metadata={
            "target_pos": target_pos,
            "pos_fallback": used_pos_fallback,
        },
    )


def _build_idiom_question(
    *,
    position: int,
    item: VocabItem,
    idiom_pool: Sequence[VocabItem],
    rng: random.Random,
    prompt_style: str,
) -> GeneratedQuestion:
    prompt = (
        f"What does the idiom {item.headword} mean?"
        if prompt_style == "practice"
        else f"Choose the meaning of the idiom '{item.headword}'"
    )
    correct = item.meaning.strip()
    used_lower = {correct.lower()}

    others = [o for o in idiom_pool if o.id != item.id and o.meaning.strip()]
    rng.shuffle(others)
    others.sort(key=lambda o: abs(o.difficulty - item.difficulty))

    distractors: list[str] = []
    note_by_lower: dict[str, str] = {}
    for other in others:
        if len(distractors) >= 3:
            break
        meaning = other.meaning.strip()
        low = meaning.lower()
        if low not in used_lower:
            distractors.append(meaning)
            used_lower.add(low)
            note_by_lower[low] = (
                f"Option '{meaning}' is the meaning of '{other.headword}'."
                if prompt_style == "practice"
                else f"That is the meaning of '{other.headword}'."
            )

    if len(distractors) < 3:
        need = 4 - (1 + len(distractors))
        raise ValidationError(
            {
                "question_count": [
                    f"Not enough distinct idiom meanings for distractors; add at least {need} more idiom(s)."
                ]
            }
        )

    options = [correct, distractors[0], distractors[1], distractors[2]]
    rng.shuffle(options)
    correct_index = options.index(correct)

    distractor_notes = {
        str(idx): note_by_lower[opt.lower()]
        for idx, opt in enumerate(options)
        if idx != correct_index and opt.lower() in note_by_lower
    }
    explanation = f"'{item.headword}' means: {correct}"
    return GeneratedQuestion(
        position=position,
        item=item,
        question_type="idiom_meaning",
        prompt=prompt,
        options=options,
        correct_index=correct_index,
        explanation=explanation,
        distractor_notes=distractor_notes,
        metadata={"target_pos": "", "pos_fallback": False},
    )


def _build_fill_blank_question(
    *,
    position: int,
    item: VocabItem,
    pool: Sequence[VocabItem],
    syn_graph: Mapping[str, set[str]],
    rng: random.Random,
) -> GeneratedQuestion | None:
    """Build a context fill-in-the-blank MCQ enforcing POS match and pairwise 2-hop guard."""
    hw = item.headword.strip()
    if not hw:
        return None
    sentences = (
        list(item.example_sentences)
        if item.example_sentences
        else ([item.example_sentence] if item.example_sentence else [])
    )
    pattern = re.compile(rf"\b{re.escape(hw)}\b", re.IGNORECASE)
    matching = [s.strip() for s in sentences if s.strip() and pattern.search(s)]
    if not matching:
        return None

    chosen_sentence = rng.choice(matching)
    masked = pattern.sub("_____", chosen_sentence, count=1)
    correct = hw
    target_pos = (item.part_of_speech or "").strip()

    def _option_closure(obj: VocabItem) -> set[str]:
        return _two_hop_synonym_closure([obj.headword, *(obj.synonyms or ())], syn_graph)

    selected_closures: list[set[str]] = [_option_closure(item)]
    used_norms: set[str] = {normalize_headword(correct)}

    others = [o for o in pool if o.id != item.id and o.headword.strip()]
    if target_pos:
        # Strict POS requirement for fill_blank: all 4 options must share POS when target POS is known
        others = [
            o
            for o in others
            if o.part_of_speech.strip() and pos_compatible(target_pos, o.part_of_speech)
        ]

    rng.shuffle(others)
    others.sort(key=lambda o: abs(o.difficulty - item.difficulty))

    distractors: list[str] = []
    note_by_lower: dict[str, str] = {}
    for other in others:
        if len(distractors) >= 3:
            break
        cand = other.headword.strip()
        cand_low = cand.lower()
        cand_norm = normalize_headword(cand)
        if not cand or cand_norm in used_norms:
            continue

        cand_closure = _option_closure(other)
        # Pairwise 2-hop guard against correct answer AND all already-picked distractors
        if any(cand_closure & prev_c for prev_c in selected_closures):
            # Shared 2-hop synonym neighborhood -> potential substitute
            continue

        distractors.append(cand)
        used_norms.add(cand_norm)
        selected_closures.append(cand_closure)
        note_by_lower[cand_low] = f"Option '{cand}' means: {other.meaning}"

    if len(distractors) < 3:
        return None

    options = [correct, distractors[0], distractors[1], distractors[2]]
    rng.shuffle(options)
    correct_index = options.index(correct)
    distractor_notes = {
        str(idx): note_by_lower.get(opt.lower(), "Distractor option.")
        for idx, opt in enumerate(options)
        if idx != correct_index
    }
    return GeneratedQuestion(
        position=position,
        item=item,
        question_type="fill_blank",
        prompt=f'Complete the sentence:\n"{masked}"',
        options=options,
        correct_index=correct_index,
        explanation=f"'{correct}' fits cleanly: {chosen_sentence}",
        distractor_notes=distractor_notes,
        metadata={
            "target_pos": target_pos,
            "pos_fallback": False,
            "two_hop_guard_applied": True,
        },
    )


def _build_odd_one_out_question(
    *,
    position: int,
    item: VocabItem,
    known_pos_map: Mapping[str, set[str]],
    rng: random.Random,
) -> GeneratedQuestion | None:
    """Build an Odd One Out MCQ skipping items with mixed-POS/style lists or insufficient terms."""
    clean_syn: list[str] = []
    seen_syn: set[str] = set()
    for raw in item.synonyms or []:
        s = raw.strip()
        if s and s.lower() not in seen_syn and s.lower() != item.headword.strip().lower():
            seen_syn.add(s.lower())
            clean_syn.append(s)

    clean_ant: list[str] = []
    seen_ant: set[str] = set()
    for raw in item.antonyms or []:
        a = raw.strip()
        if a and a.lower() not in seen_syn and a.lower() not in seen_ant:
            seen_ant.add(a.lower())
            clean_ant.append(a)

    if len(clean_syn) < 3 or len(clean_ant) < 1:
        return None

    if item.part_of_speech.strip():
        warnings = check_term_list_warnings(
            headword=item.headword,
            item_type=item.item_type,
            part_of_speech=item.part_of_speech,
            synonyms=clean_syn,
            antonyms=clean_ant,
            known_pos_by_word=known_pos_map,
        )
        if warnings:
            return None

    same_three = rng.sample(clean_syn, 3)
    odd_word = rng.choice(clean_ant)

    options = [odd_word, *same_three]
    rng.shuffle(options)
    correct_index = options.index(odd_word)

    distractor_notes = {
        str(idx): (
            f"'{opt}' is a synonym of {item.headword} (similar meaning); "
            f"'{odd_word}' is the opposite!"
        )
        for idx, opt in enumerate(options)
        if idx != correct_index
    }
    return GeneratedQuestion(
        position=position,
        item=item,
        question_type="odd_one_out",
        prompt=f"Spot the odd one out (does not match {item.headword})",
        options=options,
        correct_index=correct_index,
        explanation=f"'{odd_word}' is an antonym of {item.headword}; the other three share the same sense.",
        distractor_notes=distractor_notes,
        metadata={"target_pos": (item.part_of_speech or "").strip(), "pos_fallback": False},
    )


def build_question_for_item(
    *,
    position: int,
    item: VocabItem,
    question_type: str,
    all_active_items: Sequence[VocabItem] | None,
    rng: random.Random,
    prompt_style: str = "quiz",
    seed: int | None = None,
) -> GeneratedQuestion:
    """Build a single 4-option MCQ for `item` and `question_type`."""
    active_pool = (
        list(all_active_items)
        if all_active_items is not None
        else fetch_bounded_distractor_pool([item], limit=DEFAULT_CANDIDATE_POOL_LIMIT, seed=seed)
    )
    syn_graph = _build_synonym_graph([item, *active_pool])
    known_pos_map = _build_known_pos_map([item, *active_pool])

    if question_type == "fill_blank":
        same_type_pool = [
            it
            for it in active_pool
            if it.is_active
            and (
                it.item_type == item.item_type
                or (
                    item.item_type in {VocabItem.ItemType.SYNONYM, VocabItem.ItemType.ANTONYM}
                    and it.item_type in {VocabItem.ItemType.SYNONYM, VocabItem.ItemType.ANTONYM}
                )
            )
        ]
        built = _build_fill_blank_question(
            position=position,
            item=item,
            pool=same_type_pool,
            syn_graph=syn_graph,
            rng=rng,
        )
        if built is not None:
            return built
        fallback_map = {
            VocabItem.ItemType.SYNONYM: "find_synonym",
            VocabItem.ItemType.ANTONYM: "find_antonym",
            VocabItem.ItemType.OWS: "ows_word",
            VocabItem.ItemType.IDIOM: "idiom_meaning",
        }
        question_type = fallback_map.get(item.item_type, "find_synonym")

    if question_type == "odd_one_out":
        built = _build_odd_one_out_question(
            position=position,
            item=item,
            known_pos_map=known_pos_map,
            rng=rng,
        )
        if built is not None:
            return built
        question_type = (
            "find_antonym"
            if item.item_type == VocabItem.ItemType.ANTONYM
            else "find_synonym"
        )

    if question_type in {"find_synonym", "find_antonym"}:
        word_pool = [
            it
            for it in active_pool
            if it.is_active
            and it.item_type in {VocabItem.ItemType.SYNONYM, VocabItem.ItemType.ANTONYM}
        ]
        return _build_word_question(
            position=position,
            item=item,
            question_type=question_type,
            word_pool=word_pool,
            syn_graph=syn_graph,
            known_pos_map=known_pos_map,
            rng=rng,
            prompt_style=prompt_style,
        )

    if question_type == "ows_word":
        ows_pool = [
            it
            for it in active_pool
            if it.is_active and it.item_type == VocabItem.ItemType.OWS
        ]
        return _build_ows_question(
            position=position,
            item=item,
            ows_pool=ows_pool,
            rng=rng,
        )

    if question_type == "idiom_meaning":
        idiom_pool = [
            it
            for it in active_pool
            if it.is_active and it.item_type == VocabItem.ItemType.IDIOM
        ]
        return _build_idiom_question(
            position=position,
            item=item,
            idiom_pool=idiom_pool,
            rng=rng,
            prompt_style=prompt_style,
        )

    raise ValidationError({"question_type": [f"Unsupported question_type '{question_type}'."]})
