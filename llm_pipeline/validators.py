from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from llm_pipeline.prompts.v1.loader import ENRICHABLE_FIELD_SCHEMAS, IMMUTABLE_CORE_FIELDS
from vocab.models import VocabItem
from vocab.services.importer import sentence_contains_headword
from vocab.utils import check_term_list_warnings, normalize_headword

FORBIDDEN_PYQ_KEYS = frozenset({"pyq_tags", "pyq", "exam_year", "asked_in"})

PYQ_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pyq_keyword", re.compile(r"\b(?:pyq|previous\s+year\s+question(?:s)?)\b", re.IGNORECASE)),
    ("asked_in_phrase", re.compile(r"\basked\s+in\b", re.IGNORECASE)),
    (
        "ssc_with_year",
        re.compile(r"\bssc\s*(?:cgl|chsl|mts|cpo|steno|gd|je)?\s*(?:19|20)\d{2}\b", re.IGNORECASE),
    ),
    (
        "tier_shift_with_year",
        re.compile(
            r"\b(?:tier|shift)\s*(?:[-–—:]?\s*(?:i{1,3}|1|2|3|4))?\s*(?:of|in|dated|on|-)?\s*(?:19|20)\d{2}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "year_with_tier_shift",
        re.compile(r"\b(?:19|20)\d{2}\s*(?:tier|shift)\b", re.IGNORECASE),
    ),
)

_MOJIBAKE_MARKERS = (
    "\ufffd",
    "Ã©",
    "Ã¨",
    "Ãª",
    "Ã¼",
    "Ã¶",
    "â€™",
    "â€œ",
    "â€",
    "â€”",
    "â€“",
    "à¤",
    "à¥",
)

VALID_ITEM_TYPES = frozenset(VocabItem.ItemType.values)
VALID_AI_RELEVANCE = frozenset(VocabItem.AiExamRelevance.values)

TEXT_LENGTH_LIMITS: dict[str, tuple[int, int]] = {
    "headword": (2, 120),
    "part_of_speech": (0, 40),
    "phonetic": (0, 80),
    "meaning": (8, 400),
    "simple_explanation": (0, 400),
    "hindi_gloss": (0, 160),
    "example_sentence": (0, 320),
    "mnemonic": (0, 300),
    "usage_note": (0, 300),
    "emoji": (0, 16),
    "ai_relevance_note": (0, 240),
}


@dataclass
class ValidationResult:
    """Outcome of deterministic validation on one staged candidate."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    needs_human_review: bool = False
    normalized_headword: str = ""
    similar_matches: list[dict[str, Any]] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0


def _iter_strings(obj: Any, prefix: str = "") -> Iterable[tuple[str, str]]:
    if isinstance(obj, str):
        yield prefix or "payload", obj
    elif isinstance(obj, list):
        for idx, val in enumerate(obj):
            yield from _iter_strings(val, f"{prefix}[{idx}]")
    elif isinstance(obj, dict):
        for key, val in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield from _iter_strings(val, path)


def has_control_chars(text: str) -> bool:
    """Return True if text contains disallowed C0/C1 control characters."""
    for ch in text:
        code = ord(ch)
        if code < 32 and ch not in ("\n", "\r", "\t"):
            return True
        if 0x7F <= code <= 0x9F:
            return True
    return False


def has_mojibake(text: str) -> bool:
    """Return True if text shows Unicode replacement char or UTF-8/Latin-1 mojibake."""
    return any(marker in text for marker in _MOJIBAKE_MARKERS)


def find_pyq_claims(payload: Any) -> list[str]:
    """Detect forbidden PYQ keys or text patterns claiming past-exam years/shifts."""
    hits: list[str] = []
    if isinstance(payload, dict):
        for forbidden_key in sorted(FORBIDDEN_PYQ_KEYS & set(payload.keys())):
            hits.append(f"Forbidden PYQ field '{forbidden_key}' present in payload.")

    for path, text in _iter_strings(payload):
        for rule_name, pattern in PYQ_CLAIM_PATTERNS:
            match = pattern.search(text)
            if match:
                hits.append(
                    f"PYQ claim detected in '{path}' ({rule_name}): {match.group(0)!r}."
                )
    return hits


def _trigrams(text: str) -> set[str]:
    """Build PostgreSQL pg_trgm-compatible 3-gram set over alphanumeric tokens."""
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    grams: set[str] = set()
    for token in tokens:
        padded = f"  {token} "
        for idx in range(len(padded) - 2):
            grams.add(padded[idx : idx + 3])
    return grams


def trigram_similarity(a: str, b: str) -> float:
    """Compute pg_trgm Jaccard similarity in [0.0, 1.0]."""
    grams_a = _trigrams(a)
    grams_b = _trigrams(b)
    if not grams_a or not grams_b:
        return 0.0
    union = grams_a | grams_b
    if not union:
        return 0.0
    return len(grams_a & grams_b) / len(union)


def _check_text_bounds_and_encoding(
    field_name: str, value: Any, errors: list[str], *, required: bool = False
) -> str:
    if value is None:
        if required:
            errors.append(f"Missing required field '{field_name}'.")
        return ""
    if not isinstance(value, str):
        errors.append(f"Field '{field_name}' must be a string.")
        return ""
    cleaned = value.strip()
    if required and not cleaned:
        errors.append(f"Missing required field '{field_name}'.")
        return ""
    if has_control_chars(cleaned):
        errors.append(f"Field '{field_name}' contains disallowed control characters.")
    if has_mojibake(cleaned):
        errors.append(f"Field '{field_name}' contains corrupt encoding/mojibake.")
    if cleaned and field_name in TEXT_LENGTH_LIMITS:
        min_len, max_len = TEXT_LENGTH_LIMITS[field_name]
        if len(cleaned) < min_len:
            errors.append(
                f"Field '{field_name}' is shorter than minimum length {min_len}."
            )
        if len(cleaned) > max_len:
            errors.append(
                f"Field '{field_name}' exceeds maximum length {max_len}."
            )
    return cleaned


def _validate_term_list(
    field_name: str,
    raw: Any,
    errors: list[str],
    *,
    max_items: int = 6,
) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        errors.append(f"Field '{field_name}' must be a list of strings.")
        return []
    if len(raw) > max_items:
        errors.append(f"Field '{field_name}' exceeds max {max_items} items.")

    cleaned: list[str] = []
    seen_lower: set[str] = set()
    for idx, entry in enumerate(raw, start=1):
        if not isinstance(entry, str):
            errors.append(f"{field_name}[{idx}] must be a string.")
            continue
        term = entry.strip()
        if not term:
            errors.append(f"{field_name}[{idx}] cannot be empty.")
            continue
        if has_control_chars(term) or has_mojibake(term):
            errors.append(f"{field_name}[{idx}] has invalid control characters or mojibake.")
        if len(term) < 2 or len(term) > 50:
            errors.append(f"{field_name}[{idx}] ('{term}') length must be between 2 and 50.")
        low = term.lower()
        if low in seen_lower:
            errors.append(f"{field_name} contains duplicate entry '{term}'.")
        seen_lower.add(low)
        cleaned.append(term)
    return cleaned


def _classify_term_warnings(
    *,
    headword: str,
    item_type: str,
    part_of_speech: str,
    synonyms: Sequence[str],
    antonyms: Sequence[str],
    known_pos_by_word: dict[str, set[str]] | None,
    errors: list[str],
    warnings: list[str],
) -> None:
    term_messages = check_term_list_warnings(
        headword=headword,
        item_type=item_type,
        part_of_speech=part_of_speech,
        synonyms=synonyms,
        antonyms=antonyms,
        known_pos_by_word=known_pos_by_word,
    )
    for msg in term_messages:
        if (
            "past-tense '-ed' form" in msg
            or "looks like a noun" in msg
            or "looks like an adjective" in msg
            or "incompatible with" in msg
        ):
            errors.append(msg)
        elif item_type != VocabItem.ItemType.IDIOM and (
            "is a multi-word phrase" in msg or "is hyphenated" in msg
        ):
            warnings.append(msg)


def _validate_create_payload(
    payload: dict[str, Any],
    *,
    existing_items: Sequence[tuple[int, str, str]] = (),
    batch_headwords: Sequence[tuple[str, str]] = (),
    known_pos_by_word: dict[str, set[str]] | None = None,
) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []
    needs_human_review = False
    similar_matches: list[dict[str, Any]] = []

    errors.extend(find_pyq_claims(payload))

    item_type = _check_text_bounds_and_encoding(
        "item_type", payload.get("item_type"), errors, required=True
    ).lower()
    if item_type and item_type not in VALID_ITEM_TYPES:
        errors.append(
            f"Invalid item_type '{item_type}'. Allowed: {sorted(VALID_ITEM_TYPES)}."
        )

    headword = _check_text_bounds_and_encoding(
        "headword", payload.get("headword"), errors, required=True
    )
    norm_hw = normalize_headword(headword)
    if item_type in {
        VocabItem.ItemType.SYNONYM,
        VocabItem.ItemType.ANTONYM,
        VocabItem.ItemType.OWS,
    } and headword and len(headword.split()) > 1:
        errors.append(
            f"Headword '{headword}' for item_type '{item_type}' must be a single word."
        )

    part_of_speech = _check_text_bounds_and_encoding(
        "part_of_speech",
        payload.get("part_of_speech"),
        errors,
        required=item_type in {VocabItem.ItemType.SYNONYM, VocabItem.ItemType.ANTONYM},
    )
    _check_text_bounds_and_encoding("phonetic", payload.get("phonetic"), errors)
    _check_text_bounds_and_encoding(
        "meaning", payload.get("meaning"), errors, required=True
    )
    _check_text_bounds_and_encoding(
        "simple_explanation", payload.get("simple_explanation"), errors
    )
    _check_text_bounds_and_encoding("hindi_gloss", payload.get("hindi_gloss"), errors)
    _check_text_bounds_and_encoding("mnemonic", payload.get("mnemonic"), errors)
    _check_text_bounds_and_encoding("usage_note", payload.get("usage_note"), errors)
    _check_text_bounds_and_encoding("emoji", payload.get("emoji"), errors)
    _check_text_bounds_and_encoding(
        "ai_relevance_note", payload.get("ai_relevance_note"), errors
    )

    ai_rel_raw = payload.get("ai_exam_relevance")
    if ai_rel_raw not in (None, ""):
        if not isinstance(ai_rel_raw, str) or ai_rel_raw.strip().lower() not in VALID_AI_RELEVANCE:
            errors.append(
                f"Invalid ai_exam_relevance '{ai_rel_raw}'. Allowed: {sorted(VALID_AI_RELEVANCE)}."
            )

    raw_diff = payload.get("difficulty")
    if raw_diff is None or raw_diff == "" or isinstance(raw_diff, bool):
        errors.append("Missing or invalid integer field 'difficulty' (1..5).")
    else:
        try:
            diff_val = int(raw_diff)
        except (TypeError, ValueError):
            errors.append("Field 'difficulty' must be an integer between 1 and 5.")
        else:
            if not (1 <= diff_val <= 5):
                errors.append(f"Field 'difficulty' must be between 1 and 5 (got {diff_val}).")

    synonyms = _validate_term_list("synonyms", payload.get("synonyms"), errors)
    antonyms = _validate_term_list("antonyms", payload.get("antonyms"), errors)

    if item_type in {VocabItem.ItemType.IDIOM, VocabItem.ItemType.OWS}:
        if synonyms:
            errors.append(f"Item type '{item_type}' must have empty synonyms list.")
        if antonyms:
            errors.append(f"Item type '{item_type}' must have empty antonyms list.")

    hw_low = headword.lower()
    if hw_low:
        for field_name, terms in (("synonyms", synonyms), ("antonyms", antonyms)):
            if any(t.lower() == hw_low for t in terms):
                errors.append(
                    f"Headword '{headword}' must not appear in its own '{field_name}' list."
                )

    overlap = sorted({s.lower() for s in synonyms} & {a.lower() for a in antonyms})
    if overlap:
        errors.append(f"synonyms and antonyms overlap on: {overlap}.")

    _classify_term_warnings(
        headword=headword,
        item_type=item_type,
        part_of_speech=part_of_speech,
        synonyms=synonyms,
        antonyms=antonyms,
        known_pos_by_word=known_pos_by_word,
        errors=errors,
        warnings=warnings,
    )

    raw_examples = payload.get("example_sentences")
    single_example = _check_text_bounds_and_encoding(
        "example_sentence", payload.get("example_sentence"), errors
    )
    examples: list[str] = []
    if raw_examples is not None:
        if not isinstance(raw_examples, list):
            errors.append("Field 'example_sentences' must be a list of strings.")
        else:
            if len(raw_examples) == 0 or len(raw_examples) > 3:
                errors.append("Field 'example_sentences' must have between 1 and 3 entries.")
            for idx, entry in enumerate(raw_examples, start=1):
                if not isinstance(entry, str) or not entry.strip():
                    errors.append(f"example_sentences[{idx}] must be a non-empty string.")
                    continue
                cleaned_sent = entry.strip()
                if has_control_chars(cleaned_sent) or has_mojibake(cleaned_sent):
                    errors.append(
                        f"example_sentences[{idx}] contains control chars or mojibake."
                    )
                if len(cleaned_sent) < 8 or len(cleaned_sent) > 320:
                    errors.append(
                        f"example_sentences[{idx}] length must be between 8 and 320."
                    )
                examples.append(cleaned_sent)
    elif single_example:
        examples = [single_example]
    else:
        errors.append("At least one example sentence is required in 'example_sentences'.")

    if headword:
        for idx, sent in enumerate(examples, start=1):
            if not sentence_contains_headword(sent, headword):
                errors.append(
                    f"example_sentences[{idx}] does not contain headword '{headword}': {sent!r}"
                )
        if single_example and single_example not in examples and not sentence_contains_headword(single_example, headword):
            errors.append(
                f"example_sentence does not contain headword '{headword}': {single_example!r}"
            )

    if norm_hw:
        for batch_hw, batch_type in batch_headwords:
            if normalize_headword(batch_hw) == norm_hw:
                errors.append(
                    f"Duplicate headword '{headword}' already present in current batch/job (item_type={batch_type})."
                )
                break

        for ex_id, ex_hw, ex_type in existing_items:
            ex_norm = normalize_headword(ex_hw)
            if ex_norm == norm_hw:
                if ex_type == item_type:
                    errors.append(
                        f"Duplicate headword '{headword}' already exists in VocabItem (id={ex_id}, item_type='{ex_type}')."
                    )
                else:
                    warnings.append(
                        f"Headword '{headword}' already exists in VocabItem under different item_type '{ex_type}' (id={ex_id})."
                    )
                continue

            sim = trigram_similarity(headword, ex_hw)
            if sim > 0.85:
                needs_human_review = True
                match_info = {
                    "id": ex_id,
                    "headword": ex_hw,
                    "item_type": ex_type,
                    "similarity": round(sim, 3),
                }
                similar_matches.append(match_info)
                warnings.append(
                    f"High trigram similarity ({sim:.2f}) with existing VocabItem '{ex_hw}' (id={ex_id}, {ex_type})."
                )

    return ValidationResult(
        errors=errors,
        warnings=warnings,
        needs_human_review=needs_human_review,
        normalized_headword=norm_hw,
        similar_matches=similar_matches,
    )


def _validate_patch_payload(
    payload: dict[str, Any],
    *,
    target_item: VocabItem | None = None,
) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []

    if not payload:
        errors.append("Enrichment patch payload cannot be empty.")
        return ValidationResult(errors=errors, warnings=warnings)

    errors.extend(find_pyq_claims(payload))

    for key in sorted(payload.keys()):
        if key in IMMUTABLE_CORE_FIELDS:
            errors.append(
                f"Enrichment patch cannot modify immutable core field '{key}'."
            )
        elif key not in ENRICHABLE_FIELD_SCHEMAS:
            errors.append(
                f"Field '{key}' is not allowed in an enrichment patch."
            )

    for key in (
        "part_of_speech",
        "phonetic",
        "simple_explanation",
        "hindi_gloss",
        "mnemonic",
        "usage_note",
        "emoji",
        "ai_relevance_note",
    ):
        if key in payload:
            _check_text_bounds_and_encoding(key, payload.get(key), errors)

    if "ai_exam_relevance" in payload:
        val = payload.get("ai_exam_relevance")
        if not isinstance(val, str) or val.strip().lower() not in {"high", "medium", "low"}:
            errors.append(
                f"Invalid ai_exam_relevance '{val}' in patch. Allowed: high, medium, low."
            )

    if "example_sentences" in payload:
        raw_examples = payload.get("example_sentences")
        if not isinstance(raw_examples, list) or not (1 <= len(raw_examples) <= 3):
            errors.append("Patch 'example_sentences' must be a list of 1 to 3 strings.")
        else:
            for idx, entry in enumerate(raw_examples, start=1):
                if not isinstance(entry, str) or not entry.strip():
                    errors.append(f"Patch example_sentences[{idx}] must be non-empty.")
                    continue
                cleaned_sent = entry.strip()
                if has_control_chars(cleaned_sent) or has_mojibake(cleaned_sent):
                    errors.append(
                        f"Patch example_sentences[{idx}] contains control chars or mojibake."
                    )
                if len(cleaned_sent) < 8 or len(cleaned_sent) > 320:
                    errors.append(
                        f"Patch example_sentences[{idx}] length must be between 8 and 320."
                    )
                if target_item is not None and not sentence_contains_headword(
                    cleaned_sent, target_item.headword
                ):
                    errors.append(
                        f"Patch example_sentences[{idx}] does not contain target headword '{target_item.headword}': {cleaned_sent!r}"
                    )

    if target_item is not None:
        non_ai_fill_fields = (
            "part_of_speech",
            "phonetic",
            "simple_explanation",
            "hindi_gloss",
            "mnemonic",
            "usage_note",
            "emoji",
            "example_sentences",
        )
        for key in non_ai_fill_fields:
            if key in payload:
                existing_val = getattr(target_item, key, None)
                if existing_val:
                    errors.append(
                        f"Patch field '{key}' cannot overwrite non-empty existing field on VocabItem id={target_item.id}."
                    )

    return ValidationResult(
        errors=errors,
        warnings=warnings,
        normalized_headword=normalize_headword(target_item.headword) if target_item else "",
    )


def validate_candidate_payload(
    *,
    action_type: str,
    payload: Any,
    target_item: VocabItem | None = None,
    existing_items: Sequence[tuple[int, str, str]] = (),
    batch_headwords: Sequence[tuple[str, str]] = (),
    known_pos_by_word: dict[str, set[str]] | None = None,
) -> ValidationResult:
    """Validate an untrusted candidate payload deterministically."""
    if not isinstance(payload, dict):
        return ValidationResult(errors=["Candidate payload must be a JSON object."])

    if action_type == "patch_item":
        return _validate_patch_payload(payload, target_item=target_item)
    if action_type == "create_item":
        return _validate_create_payload(
            payload,
            existing_items=existing_items,
            batch_headwords=batch_headwords,
            known_pos_by_word=known_pos_by_word,
        )
    return ValidationResult(errors=[f"Unsupported action_type '{action_type}'."])


def load_known_pos_index() -> dict[str, set[str]]:
    """Build headword-lowercase -> set of POS tokens from existing curated/promoted items."""
    from vocab.utils import parse_pos_tokens

    index: dict[str, set[str]] = {}
    rows = VocabItem.objects.filter(
        content_source__in=[
            VocabItem.ContentSource.CURATED,
            VocabItem.ContentSource.LLM_PROMOTED,
        ]
    ).values_list("headword", "part_of_speech")
    for hw, pos in rows:
        tokens = parse_pos_tokens(pos)
        if tokens:
            index.setdefault(hw.strip().lower(), set()).update(tokens)
    return index


def validate_candidate_against_db(
    *,
    action_type: str,
    payload: Any,
    target_item: VocabItem | None = None,
    batch_headwords: Sequence[tuple[str, str]] = (),
) -> ValidationResult:
    """Load existing VocabItems and POS map from DB and run full deterministic validation."""
    existing_items = list(
        VocabItem.objects.values_list("id", "headword", "item_type")
    )
    known_pos = load_known_pos_index()
    return validate_candidate_payload(
        action_type=action_type,
        payload=payload,
        target_item=target_item,
        existing_items=existing_items,
        batch_headwords=batch_headwords,
        known_pos_by_word=known_pos,
    )
