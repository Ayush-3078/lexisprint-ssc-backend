"""Pure, deterministic (seed-injectable) MCQ generator for SSC CGL timed quizzes."""

from __future__ import annotations

import random
from typing import Sequence

from rest_framework.exceptions import ValidationError

from quizzes.models import QuizQuestion
from vocab.models import VocabItem
from vocab.services.question_generator import GeneratedQuestion, build_question_for_item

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
    return [
        build_question_for_item(
            position=pos,
            item=item,
            question_type=qtype,
            all_active_items=all_active_items,
            rng=rng,
            prompt_style="quiz",
        )
        for pos, (item, qtype) in enumerate(selected, start=1)
    ]
