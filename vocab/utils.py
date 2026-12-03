"""Shared text normalization, search-text building, and POS/style heuristic checks."""
from __future__ import annotations

import re
from typing import Mapping, Sequence

_VERB_SUFFIX_EXCEPTIONS = frozenset(
    {
        "comment",
        "cement",
        "complement",
        "document",
        "experiment",
        "ferment",
        "implement",
        "lament",
        "mention",
        "ornament",
        "partition",
        "petition",
        "question",
        "sanction",
        "sentence",
        "silence",
        "station",
        "supplement",
        "torment",
    }
)

_BASE_ED_VERBS = frozenset(
    {
        "bleed",
        "breed",
        "embed",
        "exceed",
        "feed",
        "heed",
        "imbed",
        "need",
        "proceed",
        "seed",
        "shed",
        "shred",
        "speed",
        "succeed",
        "wed",
    }
)


def normalize_headword(headword: str) -> str:
    """Return canonical alphanumeric-lowercase key for deduplicating headwords across tracks."""
    return re.sub(r"[^a-z0-9]+", "", (headword or "").strip().lower())


def parse_pos_tokens(part_of_speech: str) -> set[str]:
    """Split a free-text part_of_speech field (e.g. 'adjective / noun') into normalized tokens."""
    if not part_of_speech:
        return set()
    tokens: set[str] = set()
    for chunk in re.split(r"[/,;]+", part_of_speech.lower()):
        cleaned = chunk.strip()
        if cleaned:
            tokens.add(cleaned)
    return tokens


def pos_compatible(pos_a: str, pos_b: str) -> bool:
    """Return True when two POS strings overlap or either side is unspecified."""
    tokens_a = parse_pos_tokens(pos_a)
    tokens_b = parse_pos_tokens(pos_b)
    if not tokens_a or not tokens_b:
        return True
    return bool(tokens_a & tokens_b)


def build_search_text(
    *,
    headword: str,
    meaning: str = "",
    hindi_gloss: str = "",
    synonyms: Sequence[str] = (),
    antonyms: Sequence[str] = (),
) -> str:
    """Build canonical lowercased search blob for GIN trigram indexing."""
    parts: list[str] = []
    for raw in (headword, meaning, hindi_gloss, *(synonyms or ()), *(antonyms or ())):
        cleaned = str(raw).strip().lower() if raw else ""
        if cleaned:
            parts.append(cleaned)
    return " ".join(parts)


def check_term_list_warnings(
    *,
    headword: str,
    item_type: str,
    part_of_speech: str,
    synonyms: Sequence[str],
    antonyms: Sequence[str],
    known_pos_by_word: Mapping[str, set[str]] | None = None,
) -> list[str]:
    """Return non-fatal POS, tense, and style warnings for synonym/antonym lists."""
    pos_tokens = parse_pos_tokens(part_of_speech)
    if not pos_tokens:
        return []

    hw = (headword or "").strip()
    hw_low = hw.lower()
    single_word_hw = bool(hw) and " " not in hw
    is_word_type = item_type in {"synonym", "antonym"}
    strict_verb = pos_tokens == {"verb"}
    strict_adj = pos_tokens == {"adjective"}
    warnings: list[str] = []

    for field_name, terms in (("synonyms", synonyms or ()), ("antonyms", antonyms or ())):
        for raw in terms:
            term = str(raw).strip()
            if not term:
                continue
            term_low = term.lower()

            if is_word_type and single_word_hw and len(term.split()) >= 2:
                warnings.append(
                    f"{field_name} term {term!r} is a multi-word phrase for single-word headword {hw!r}."
                )

            if is_word_type and "-" not in hw and "-" in term:
                warnings.append(
                    f"{field_name} term {term!r} is hyphenated for unhyphenated headword {hw!r}."
                )

            if (
                "verb" in pos_tokens
                and "adjective" not in pos_tokens
                and not hw_low.endswith("ed")
                and re.fullmatch(r"[a-z]{4,}ed", term_low)
                and term_low not in _BASE_ED_VERBS
            ):
                warnings.append(
                    f"{field_name} term {term!r} appears to be a past-tense '-ed' form for verb {hw!r}."
                )

            if strict_verb and " " not in term_low and term_low not in _VERB_SUFFIX_EXCEPTIONS:
                if term_low.endswith(("tion", "sion", "ment", "ness", "ity", "ance", "ence")):
                    warnings.append(
                        f"{field_name} term {term!r} looks like a noun for verb headword {hw!r}."
                    )
                elif term_low.endswith(("ous", "ious", "eous", "ful", "less", "able", "ible", "ated")):
                    warnings.append(
                        f"{field_name} term {term!r} looks like an adjective for verb headword {hw!r}."
                    )

            if strict_adj and " " not in term_low:
                if term_low.endswith(("ness", "tion", "sion", "ment", "ity")):
                    warnings.append(
                        f"{field_name} term {term!r} looks like a noun for adjective headword {hw!r}."
                    )

            if known_pos_by_word and term_low in known_pos_by_word:
                term_pos = known_pos_by_word[term_low]
                if term_pos and not (pos_tokens & term_pos):
                    warnings.append(
                        f"{field_name} term {term!r} has POS {sorted(term_pos)} incompatible with {hw!r} ({sorted(pos_tokens)})."
                    )

    return warnings
