"""Isolated multi-provider LLM gateway for offline vocabulary generation & verification."""
from __future__ import annotations

from llm_gateway.security import UNTRUSTED_DATA_SYSTEM_PREAMBLE, wrap_untrusted
from llm_gateway.types import (
    AuthError,
    BadRequest,
    LLMDisabledError,
    LLMError,
    LLMResponse,
    MalformedResponse,
    ModelNotFound,
    NoEligibleModel,
    RateLimited,
    ServerError,
    Timeout,
)

__all__ = [
    "AuthError",
    "BadRequest",
    "LLMDisabledError",
    "LLMError",
    "LLMResponse",
    "MalformedResponse",
    "ModelNotFound",
    "NoEligibleModel",
    "RateLimited",
    "ServerError",
    "Timeout",
    "UNTRUSTED_DATA_SYSTEM_PREAMBLE",
    "complete",
    "wrap_untrusted",
]


def __getattr__(name: str):
    if name == "complete":
        from llm_gateway.orchestrator import complete

        return complete
    raise AttributeError(name)
