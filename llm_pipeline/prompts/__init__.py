from llm_pipeline.prompts.v1.loader import PROMPT_VERSION as V1_PROMPT_VERSION
from llm_pipeline.prompts.v1.loader import build_enrichment_schema
from llm_pipeline.prompts.v1.loader import load_prompt as load_v1_prompt
from llm_pipeline.prompts.v1.loader import load_schema as load_v1_schema
from llm_pipeline.prompts.v2.loader import PROMPT_VERSION as V2_PROMPT_VERSION
from llm_pipeline.prompts.v2.loader import load_prompt as load_v2_prompt
from llm_pipeline.prompts.v2.loader import load_schema as load_v2_schema

PROMPT_VERSION = V2_PROMPT_VERSION
VALID_PROMPT_VERSIONS = ("v1", "v2")


def get_prompt(name: str, *, version: str = V2_PROMPT_VERSION) -> str:
    if version == "v1":
        return load_v1_prompt(name)
    if version == "v2":
        return load_v2_prompt(name)
    raise ValueError(f"Unsupported prompt_version '{version}'. Allowed: {VALID_PROMPT_VERSIONS}.")


def get_schema(name: str, *, version: str = V2_PROMPT_VERSION) -> dict:
    if version == "v1":
        return load_v1_schema(name)
    if version == "v2":
        return load_v2_schema(name)
    raise ValueError(f"Unsupported prompt_version '{version}'. Allowed: {VALID_PROMPT_VERSIONS}.")


load_prompt = load_v2_prompt
load_schema = load_v2_schema

__all__ = [
    "PROMPT_VERSION",
    "V1_PROMPT_VERSION",
    "V2_PROMPT_VERSION",
    "VALID_PROMPT_VERSIONS",
    "build_enrichment_schema",
    "get_prompt",
    "get_schema",
    "load_prompt",
    "load_schema",
]
