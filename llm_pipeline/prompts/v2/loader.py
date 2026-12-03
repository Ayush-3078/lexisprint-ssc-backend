from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from llm_pipeline.prompts.v1.loader import load_prompt as load_v1_prompt
from llm_pipeline.prompts.v1.loader import load_schema as load_v1_schema

PROMPT_VERSION = "v2"
_PROMPTS_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=16)
def load_prompt(name: str) -> str:
    """Load a UTF-8 prompt template from prompts/v2/, falling back to v1 for shared tasks."""
    path = _PROMPTS_DIR / name
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return load_v1_prompt(name)


@lru_cache(maxsize=16)
def load_schema(name: str) -> dict[str, Any]:
    """Load a JSON schema from prompts/v2/, falling back to v1 for shared tasks."""
    path = _PROMPTS_DIR / name
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return load_v1_schema(name)
