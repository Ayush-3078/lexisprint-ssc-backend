"""Shared, deterministic (seed-injectable) MCQ generator for Quizzes & Practice Arena."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Sequence

from rest_framework.exceptions import ValidationError

from vocab.models import VocabItem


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


def _build_word_question(
    *,
    position: int,
    item: VocabItem,
    question_type: str,
    word_pool: Sequence[VocabItem],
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
    forbidden_lower = {item.headword.strip().lower()} | {v.lower() for v in valid_answers}

    distractors: list[str] = []
    used_lower: set[str] = set(forbidden_lower)
    note_by_lower: dict[str, str] = {}

    # At most ONE trap distractor from opposite-polarity list
    trap_candidates = [t for t in trap_source if t.lower() not in used_lower]
    if trap_candidates:
        trap = rng.choice(trap_candidates)
        distractors.append(trap)
        used_lower.add(trap.lower())
        if prompt_style == "practice":
            note_by_lower[trap.lower()] = f"Option '{trap}' is an {trap_kind} of {item.headword}." if trap_kind == "antonym" else f"Option '{trap}' is a {trap_kind} of {item.headword}."
        else:
            note_by_lower[trap.lower()] = f"SSC Trap: '{trap}' is an {trap_kind} of {item.headword}."

    # Remaining distractors drawn from other active word items sorted by closest difficulty
    others = [o for o in word_pool if o.id != item.id]
    rng.shuffle(others)
    others.sort(key=lambda o: abs(o.difficulty - item.difficulty))

    for other in others:
        if len(distractors) >= 3:
            break
        candidate_terms = list(other.synonyms) + list(other.antonyms)
        rng.shuffle(candidate_terms)
        for term in candidate_terms:
            clean = term.strip()
            low = clean.lower()
            if clean and low not in used_lower:
                distractors.append(clean)
                used_lower.add(low)
                note_by_lower[low] = (
                    f"Option '{clean}' relates to '{other.headword}' ({other.meaning})."
                    if prompt_style == "practice"
                    else f"'{clean}' relates to '{other.headword}' ({other.meaning})"
                )
                break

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

    others = [
        o
        for o in ows_pool
        if o.id != item.id
        and o.headword.strip()
        and o.meaning.strip().lower() != own_meaning_low
    ]
    rng.shuffle(others)
    # Prefer same difficulty band (<=1 diff) / closest difficulty first
    others.sort(key=lambda o: (abs(o.difficulty - item.difficulty) > 1, abs(o.difficulty - item.difficulty)))

    distractors: list[str] = []
    note_by_lower: dict[str, str] = {}
    for other in others:
        if len(distractors) >= 3:
            break
        hw = other.headword.strip()
        low = hw.lower()
        if low not in used_lower:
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
    )


def _build_fill_blank_question(
    *,
    position: int,
    item: VocabItem,
    pool: Sequence[VocabItem],
    rng: random.Random,
) -> GeneratedQuestion | None:
    """Build a context fill-in-the-blank MCQ if a literal headword match exists in examples."""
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

    forbidden_lower = {correct.lower()} | {
        s.strip().lower() for s in (item.synonyms or []) if s.strip()
    }
    others = [o for o in pool if o.id != item.id and o.headword.strip()]
    rng.shuffle(others)
    item_pos = (item.part_of_speech or "").strip().lower()
    others.sort(
        key=lambda o: (
            bool(item_pos and (o.part_of_speech or "").strip().lower() != item_pos),
            abs(o.difficulty - item.difficulty),
        )
    )

    distractors: list[str] = []
    note_by_lower: dict[str, str] = {}
    used_lower = set(forbidden_lower)
    for other in others:
        if len(distractors) >= 3:
            break
        cand = other.headword.strip()
        low = cand.lower()
        if cand and low not in used_lower:
            distractors.append(cand)
            used_lower.add(low)
            note_by_lower[low] = f"Option '{cand}' means: {other.meaning}"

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
    )


def _build_odd_one_out_question(
    *,
    position: int,
    item: VocabItem,
    rng: random.Random,
) -> GeneratedQuestion | None:
    """Build an Odd One Out MCQ with 3 synonyms of `item` and 1 antonym as the odd word."""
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
    )


def build_question_for_item(
    *,
    position: int,
    item: VocabItem,
    question_type: str,
    all_active_items: Sequence[VocabItem],
    rng: random.Random,
    prompt_style: str = "quiz",
) -> GeneratedQuestion:
    """Build a single 4-option MCQ for `item` and `question_type`."""
    if question_type == "fill_blank":
        same_type_pool = [
            it
            for it in all_active_items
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
            rng=rng,
        )
        if built is not None:
            return built
        # Fallback cleanly if example sentence lacks exact headword match
        fallback_map = {
            VocabItem.ItemType.SYNONYM: "find_synonym",
            VocabItem.ItemType.ANTONYM: "find_antonym",
            VocabItem.ItemType.OWS: "ows_word",
            VocabItem.ItemType.IDIOM: "idiom_meaning",
        }
        question_type = fallback_map.get(item.item_type, "find_synonym")

    if question_type == "odd_one_out":
        built = _build_odd_one_out_question(position=position, item=item, rng=rng)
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
            for it in all_active_items
            if it.is_active
            and it.item_type in {VocabItem.ItemType.SYNONYM, VocabItem.ItemType.ANTONYM}
        ]
        return _build_word_question(
            position=position,
            item=item,
            question_type=question_type,
            word_pool=word_pool,
            rng=rng,
            prompt_style=prompt_style,
        )

    if question_type == "ows_word":
        ows_pool = [
            it
            for it in all_active_items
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
            for it in all_active_items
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
