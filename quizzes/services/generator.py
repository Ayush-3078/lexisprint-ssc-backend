"""Pure, deterministic (seed-injectable) MCQ generator for SSC CGL timed quizzes."""

from __future__ import annotations

import random
from typing import Sequence

from rest_framework.exceptions import ValidationError

from quizzes.models import QuizQuestion
from vocab.models import VocabItem, is_item_visible_to_learners
from vocab.services.question_generator import GeneratedQuestion, build_question_for_item
from vocab.utils import normalize_headword

QUIZ_SUPPORTED_TYPES = {
    VocabItem.ItemType.SYNONYM,
    VocabItem.ItemType.ANTONYM,
    VocabItem.ItemType.IDIOM,
}


def _question_type_for_item(item: VocabItem) -> str | None:
    if item.item_type == VocabItem.ItemType.SYNONYM and item.synonyms:
        return QuizQuestion.QuestionType.FIND_SYNONYM
    if item.item_type == VocabItem.ItemType.ANTONYM and item.antonyms:
        return QuizQuestion.QuestionType.FIND_ANTONYM
    if item.item_type == VocabItem.ItemType.IDIOM and item.meaning:
        return QuizQuestion.QuestionType.IDIOM_MEANING
    return None


def generate_questions(
    *,
    target_items: Sequence[VocabItem],
    all_active_items: Sequence[VocabItem] | None,
    question_count: int,
    mode_label: str,
    seed: int | None = None,
) -> list[GeneratedQuestion]:
    """Generate `question_count` MCQ questions with verified distractor & uniqueness guarantees."""
    rng = random.Random(seed)

    eligible: list[tuple[VocabItem, str]] = []
    seen_ids: set[int] = set()
    for item in target_items:
        if not is_item_visible_to_learners(item) or item.id in seen_ids:
            continue
        qtype = _question_type_for_item(item)
        if qtype is not None:
            eligible.append((item, qtype))
            seen_ids.add(item.id)

    unique_norm_count = len({normalize_headword(it.headword) for it, _ in eligible})
    if unique_norm_count < question_count:
        if unique_norm_count == 0:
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
                    f"(have {unique_norm_count}, need at least {question_count})."
                ]
            }
        )

    shuffled = list(eligible)
    rng.shuffle(shuffled)
    selected: list[tuple[VocabItem, str]] = []
    seen_norms: set[str] = set()
    for item, qtype in shuffled:
        norm = normalize_headword(item.headword)
        if norm in seen_norms:
            continue
        seen_norms.add(norm)
        selected.append((item, qtype))
        if len(selected) >= question_count:
            break

    return [
        build_question_for_item(
            position=pos,
            item=item,
            question_type=qtype,
            all_active_items=all_active_items,
            rng=rng,
            prompt_style="quiz",
            seed=seed,
        )
        for pos, (item, qtype) in enumerate(selected, start=1)
    ]
