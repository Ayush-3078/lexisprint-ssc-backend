from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

PROMPT_VERSION = "v1"
_PROMPTS_DIR = Path(__file__).resolve().parent

IMMUTABLE_CORE_FIELDS = frozenset(
    {
        "headword",
        "meaning",
        "synonyms",
        "antonyms",
        "item_type",
        "slug",
        "pyq_tags",
    }
)

ENRICHABLE_FIELD_SCHEMAS: dict[str, dict[str, Any]] = {
    "part_of_speech": {"type": "string", "minLength": 1, "maxLength": 40},
    "phonetic": {"type": "string", "maxLength": 80},
    "simple_explanation": {"type": "string", "minLength": 5, "maxLength": 400},
    "hindi_gloss": {"type": "string", "minLength": 1, "maxLength": 160},
    "example_sentences": {
        "type": "array",
        "minItems": 1,
        "maxItems": 3,
        "items": {"type": "string", "minLength": 8, "maxLength": 320},
    },
    "mnemonic": {"type": "string", "minLength": 5, "maxLength": 300},
    "usage_note": {"type": "string", "minLength": 5, "maxLength": 300},
    "emoji": {"type": "string", "maxLength": 16},
    "ai_exam_relevance": {
        "type": "string",
        "enum": ["high", "medium", "low"],
    },
    "ai_relevance_note": {"type": "string", "maxLength": 240},
}


@lru_cache(maxsize=16)
def load_prompt(name: str) -> str:
    """Load a UTF-8 prompt template from prompts/v1/."""
    path = _PROMPTS_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=16)
def load_schema(name: str) -> dict[str, Any]:
    """Load a JSON schema from prompts/v1/."""
    path = _PROMPTS_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Schema file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_enrichment_schema(fields: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """Build a strict JSON Schema allowing only the requested enrichable fields."""
    if not fields:
        raise ValueError("At least one enrichable field must be specified.")

    properties: dict[str, Any] = {}
    required: list[str] = []
    for field_name in fields:
        if field_name in IMMUTABLE_CORE_FIELDS:
            raise ValueError(
                f"Enrichment cannot target immutable core field '{field_name}'."
            )
        if field_name not in ENRICHABLE_FIELD_SCHEMAS:
            raise ValueError(
                f"Field '{field_name}' is not an allowed enrichment target. "
                f"Allowed: {sorted(ENRICHABLE_FIELD_SCHEMAS)}"
            )
        properties[field_name] = ENRICHABLE_FIELD_SCHEMAS[field_name]
        required.append(field_name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }
