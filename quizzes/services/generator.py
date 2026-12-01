"""Pure, deterministic (seed-injectable) MCQ generator for SSC CGL quizzes.

Minimum pool requirements:
- Target pool must contain at least `question_count` active items matching the mode
  that have the required answer field (synonyms for `synonym`, antonyms for `antonym`,
  meaning for `idiom`).
- Word questions (`find_synonym` / `find_antonym`) require at least 3 distinct
  non-conflicting distractor terms across the active word pool.
- Idiom questions (`idiom_meaning`) require at least 4 distinct active idioms so each
  question can draw 3 distinct distractor meanings.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Sequence

from rest_framework.exceptions import ValidationError

from quizzes.models import QuizQuestion
from vocab.models import VocabItem

QUIZ_SUPPORTED_TYPES = {
    VocabItem.ItemType.SYNONYM,
    VocabItem.ItemType.ANTONYM,
    VocabItem.ItemType.IDIOM,
}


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


def _question_type_for_item(item: VocabItem) -> str | None:
    if item.item_type == VocabItem.ItemType.SYNONYM and item.synonyms:
        return QuizQuestion.QuestionType.FIND_SYNONYM
    if item.item_type == VocabItem.ItemType.ANTONYM and item.antonyms:
        return QuizQuestion.QuestionType.FIND_ANTONYM
    if item.item_type == VocabItem.ItemType.IDIOM and item.meaning:
        return QuizQuestion.QuestionType.IDIOM_MEANING
    return None


def _build_word_question(
    *,
    position: int,
    item: VocabItem,
    question_type: str,
    word_pool: Sequence[VocabItem],
    rng: random.Random,
) -> GeneratedQuestion:
    is_syn = question_type == QuizQuestion.QuestionType.FIND_SYNONYM
    if is_syn:
        prompt = f"Select the word most similar in meaning to {item.headword}"
        valid_answers = [s.strip() for s in item.synonyms if s.strip()]
        trap_source = [a.strip() for a in item.antonyms if a.strip()]
        trap_label = f"antonym of {item.headword}"
    else:
        prompt = f"Select the word opposite in meaning to {item.headword}"
        valid_answers = [a.strip() for a in item.antonyms if a.strip()]
        trap_source = [s.strip() for s in item.synonyms if s.strip()]
        trap_label = f"synonym of {item.headword}"

    correct = rng.choice(valid_answers)
    forbidden_lower = {item.headword.strip().lower()} | {v.lower() for v in valid_answers}

    distractors: list[str] = []
    used_lower: set[str] = set(forbidden_lower)
    note_by_lower: dict[str, str] = {}

    # (a) Include at most ONE trap distractor from the item's opposite-polarity list
    trap_candidates = [t for t in trap_source if t.lower() not in used_lower]
    if trap_candidates:
        trap = rng.choice(trap_candidates)
        distractors.append(trap)
        used_lower.add(trap.lower())
        note_by_lower[trap.lower()] = f"SSC Trap: '{trap}' is an {trap_label}."

    # (b) Draw remaining distractors from other active word items sorted by closest difficulty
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
                    f"'{clean}' relates to '{other.headword}' ({other.meaning})"
                )
                break

    if len(distractors) < 3:
        raise ValidationError(
            {
                "question_count": [
                    f"Not enough distinct distractors for '{item.headword}' "
                    f"(found {len(distractors)}, need 3). Add more active word items."
                ]
            }
        )

    options = [correct, distractors[0], distractors[1], distractors[2]]
    rng.shuffle(options)
    correct_index = options.index(correct)

    distractor_notes: dict[str, str] = {}
    for idx, opt in enumerate(options):
        if idx == correct_index:
            continue
        distractor_notes[str(idx)] = note_by_lower.get(opt.lower(), "Distractor option.")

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


def _build_idiom_question(
    *,
    position: int,
    item: VocabItem,
    idiom_pool: Sequence[VocabItem],
    rng: random.Random,
) -> GeneratedQuestion:
    prompt = f"Choose the meaning of the idiom '{item.headword}'"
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
            note_by_lower[low] = f"That is the meaning of '{other.headword}'."

    if len(distractors) < 3:
        raise ValidationError(
            {
                "question_count": [
                    f"Not enough distinct idiom meanings for '{item.headword}' "
                    f"(found {len(distractors)} distractors, need at least 4 active idioms)."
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
        question_type=QuizQuestion.QuestionType.IDIOM_MEANING,
        prompt=prompt,
        options=options,
        correct_index=correct_index,
        explanation=explanation,
        distractor_notes=distractor_notes,
    )


def generate_questions(
    *,
    target_items: Sequence[VocabItem],
    all_active_items: Sequence[VocabItem],
    question_count: int,
    mode_label: str,
    seed: int | None = None,
) -> list[GeneratedQuestion]:
    """Generate `question_count` MCQ questions with verified distractor & uniqueness guarantees."""
    rng = random.Random(seed)

    eligible: list[tuple[VocabItem, str]] = []
    seen_ids: set[int] = set()
    for item in target_items:
        if not item.is_active or item.id in seen_ids:
            continue
        qtype = _question_type_for_item(item)
        if qtype is not None:
            eligible.append((item, qtype))
            seen_ids.add(item.id)

    if len(eligible) < question_count:
        if len(eligible) == 0:
            raise ValidationError(
                {
                    "mode": [
                        f"No eligible items available for mode '{mode_label}'. "
                        f"At least {question_count} item(s) needed."
                    ]
                }
            )
        raise ValidationError(
            {
                "question_count": [
                    f"Not enough eligible items for mode '{mode_label}' "
                    f"(have {len(eligible)}, need at least {question_count})."
                ]
            }
        )

    selected = rng.sample(eligible, k=question_count)

    word_pool = [
        it
        for it in all_active_items
        if it.is_active
        and it.item_type in {VocabItem.ItemType.SYNONYM, VocabItem.ItemType.ANTONYM}
    ]
    idiom_pool = [
        it
        for it in all_active_items
        if it.is_active and it.item_type == VocabItem.ItemType.IDIOM
    ]

    generated: list[GeneratedQuestion] = []
    for pos, (item, qtype) in enumerate(selected, start=1):
        if qtype in {
            QuizQuestion.QuestionType.FIND_SYNONYM,
            QuizQuestion.QuestionType.FIND_ANTONYM,
        }:
            generated.append(
                _build_word_question(
                    position=pos,
                    item=item,
                    question_type=qtype,
                    word_pool=word_pool,
                    rng=rng,
                )
            )
        else:
            generated.append(
                _build_idiom_question(
                    position=pos,
                    item=item,
                    idiom_pool=idiom_pool,
                    rng=rng,
                )
            )

    return generated
