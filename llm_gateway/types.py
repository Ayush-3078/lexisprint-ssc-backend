"""Normalized response dataclass and typed exception hierarchy for llm_gateway."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from llm_gateway.security import redact_secrets


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by every provider adapter and the orchestrator."""

    text: str
    parsed_json: Any | None
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    finish_reason: str
    raw_status: int
    family: str = ""
    rate_limit_headers: dict[str, str] = field(default_factory=dict)


class LLMError(Exception):
    """Base gateway error that guarantees secret redaction in messages and repr."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        model: str = "",
        http_status: int | None = None,
    ) -> None:
        clean_msg = redact_secrets(str(message))
        super().__init__(clean_msg)
        self.message = clean_msg
        self.provider = provider
        self.model = model
        self.http_status = http_status

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(provider={self.provider!r}, "
            f"model={self.model!r}, http_status={self.http_status!r}, "
            f"message={self.message!r})"
        )


class LLMDisabledError(LLMError):
    """Raised when LLM_ENABLED or DB LLMSettings.enabled kill switch is off."""


class NoEligibleModel(LLMError):
    """Raised when no configured provider/model passes key, family, circuit, or quota gates."""


class AuthError(LLMError):
    """Raised on HTTP 401/403 authentication or permission errors (triggers circuit open)."""


class RateLimited(LLMError):
    """Raised on HTTP 429 or local RPM/daily quota blocks."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        provider: str = "",
        model: str = "",
        http_status: int | None = 429,
    ) -> None:
        super().__init__(message, provider=provider, model=model, http_status=http_status)
        self.retry_after = retry_after


class ModelNotFound(LLMError):
    """Raised on HTTP 404 or provider model-not-found responses."""


class ServerError(LLMError):
    """Raised on HTTP 5xx / transient capacity errors (e.g. 498, 500, 502, 503, 504)."""


class Timeout(LLMError):
    """Raised when an HTTP request exceeds connect/read timeout."""


class BadRequest(LLMError):
    """Raised on HTTP 400 / 413 / 422 non-retryable client request errors."""


class MalformedResponse(LLMError):
    """Raised when response JSON/schema validation fails after repair retry."""
