"""Provider HTTP adapters over httpx (Gemini native REST and OpenAI-compatible)."""
from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx

from llm_gateway.security import redact_secrets
from llm_gateway.types import (
    AuthError,
    BadRequest,
    LLMResponse,
    MalformedResponse,
    ModelNotFound,
    RateLimited,
    ServerError,
    Timeout,
)

_RETRY_IN_SECONDS_RE = re.compile(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)
_RATE_HEADER_KEYS = (
    "retry-after",
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
)


def _extract_rate_limit_headers(headers: httpx.Headers) -> dict[str, str]:
    found: dict[str, str] = {}
    for key in _RATE_HEADER_KEYS:
        val = headers.get(key)
        if val is not None:
            found[key] = val
    return found


def _parse_retry_after(headers: httpx.Headers, body_text: str = "") -> float | None:
    raw = headers.get("retry-after")
    if raw:
        try:
            return max(0.0, float(raw.strip()))
        except ValueError:
            pass
    m = _RETRY_IN_SECONDS_RE.search(body_text or "")
    if m:
        try:
            return max(0.0, float(m.group(1)))
        except ValueError:
            pass
    return None


def _extract_error_message(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                return redact_secrets(str(err.get("message") or data))
            if isinstance(err, str):
                return redact_secrets(err)
            if "detail" in data or "title" in data:
                return redact_secrets(str(data.get("detail") or data.get("title")))
    except Exception:
        pass
    return redact_secrets(resp.text[:300] or f"HTTP {resp.status_code}")


def _map_http_error(
    *,
    provider: str,
    model: str,
    resp: httpx.Response,
) -> Exception:
    status = resp.status_code
    msg = _extract_error_message(resp)
    lower = msg.lower()

    if status in (401, 403):
        return AuthError(msg, provider=provider, model=model, http_status=status)
    if status == 429:
        retry_after = _parse_retry_after(resp.headers, resp.text)
        return RateLimited(msg, retry_after=retry_after, provider=provider, model=model, http_status=429)
    if status == 404 or ("model" in lower and "not found" in lower):
        return ModelNotFound(msg, provider=provider, model=model, http_status=status)
    if status in (400, 413, 422):
        return BadRequest(msg, provider=provider, model=model, http_status=status)
    if status == 498 or status >= 500:
        return ServerError(msg, provider=provider, model=model, http_status=status)
    return ServerError(msg, provider=provider, model=model, http_status=status)


class BaseProviderAdapter(ABC):
    """Abstract base adapter normalizing requests, responses, and typed errors."""

    provider_name: str
    supports_json_schema: bool = False

    def __init__(
        self,
        *,
        provider_name: str,
        base_url: str,
        api_key: str,
        timeout_s: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.timeout_s = float(timeout_s)
        self._transport = transport

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(provider={self.provider_name!r}, base_url={self.base_url!r})"

    def _build_client(self) -> httpx.Client:
        kwargs: dict[str, Any] = {"timeout": httpx.Timeout(self.timeout_s)}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.Client(**kwargs)

    @abstractmethod
    def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        json_mode: bool = False,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        seed: int | None = None,
    ) -> LLMResponse:
        raise NotImplementedError

    @abstractmethod
    def list_models(self) -> list[str]:
        raise NotImplementedError


class GeminiAdapter(BaseProviderAdapter):
    """Google Gemini REST v1beta adapter using x-goog-api-key header."""

    supports_json_schema: bool = True

    def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        json_mode: bool = False,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        seed: int | None = None,
    ) -> LLMResponse:
        clean_model = model[7:] if model.startswith("models/") else model
        url = f"{self.base_url}/models/{clean_model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        gen_cfg: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if seed is not None:
            gen_cfg["seed"] = int(seed)
        if json_mode or json_schema is not None:
            gen_cfg["responseMimeType"] = "application/json"
        if json_schema is not None:
            gen_cfg["responseJsonSchema"] = json_schema

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen_cfg,
        }
        if system.strip():
            payload["systemInstruction"] = {"parts": [{"text": system}]}

        started = time.perf_counter()
        try:
            with self._build_client() as client:
                resp = client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise Timeout(
                f"Gemini request timed out after {self.timeout_s}s.",
                provider=self.provider_name,
                model=clean_model,
            ) from exc
        except httpx.HTTPError as exc:
            raise ServerError(
                f"Gemini transport error: {exc}",
                provider=self.provider_name,
                model=clean_model,
            ) from exc

        latency_ms = max(0, int((time.perf_counter() - started) * 1000))
        if resp.status_code >= 400:
            raise _map_http_error(provider=self.provider_name, model=clean_model, resp=resp)

        try:
            data = resp.json()
        except Exception as exc:
            raise MalformedResponse(
                "Gemini returned non-JSON HTTP body.",
                provider=self.provider_name,
                model=clean_model,
                http_status=resp.status_code,
            ) from exc

        candidates = data.get("candidates") or []
        if not candidates:
            prompt_fb = data.get("promptFeedback") or {}
            block_reason = prompt_fb.get("blockReason") or "no_candidates"
            raise MalformedResponse(
                f"Gemini returned no candidates (reason={block_reason}).",
                provider=self.provider_name,
                model=clean_model,
                http_status=resp.status_code,
            )

        cand = candidates[0]
        finish_reason = str(cand.get("finishReason") or "")
        parts = ((cand.get("content") or {}).get("parts")) or []
        text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
        if not text and finish_reason not in ("", "STOP"):
            raise MalformedResponse(
                f"Gemini candidate produced empty text (finishReason={finish_reason}).",
                provider=self.provider_name,
                model=clean_model,
                http_status=resp.status_code,
            )

        usage = data.get("usageMetadata") or {}
        input_tokens = int(usage.get("promptTokenCount") or 0)
        output_tokens = int(usage.get("candidatesTokenCount") or 0)

        return LLMResponse(
            text=text,
            parsed_json=None,
            provider=self.provider_name,
            model=clean_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            finish_reason=finish_reason or "STOP",
            raw_status=resp.status_code,
            rate_limit_headers=_extract_rate_limit_headers(resp.headers),
        )

    def list_models(self) -> list[str]:
        url = f"{self.base_url}/models"
        headers = {"x-goog-api-key": self._api_key}
        try:
            with self._build_client() as client:
                resp = client.get(url, headers=headers)
        except httpx.TimeoutException as exc:
            raise Timeout("Gemini list_models timed out.", provider=self.provider_name) from exc
        except httpx.HTTPError as exc:
            raise ServerError(f"Gemini list_models error: {exc}", provider=self.provider_name) from exc

        if resp.status_code >= 400:
            raise _map_http_error(provider=self.provider_name, model="", resp=resp)
        data = resp.json()
        models: list[str] = []
        for entry in data.get("models") or []:
            if isinstance(entry, dict) and entry.get("name"):
                name = str(entry["name"])
                models.append(name[7:] if name.startswith("models/") else name)
        return sorted(models)


class OpenAICompatibleAdapter(BaseProviderAdapter):
    """OpenAI-compatible REST adapter used for Groq and NVIDIA NIM."""

    supports_json_schema: bool = False

    def __init__(
        self,
        *,
        provider_name: str,
        base_url: str,
        api_key: str,
        timeout_s: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        supports_json_schema: bool = False,
    ) -> None:
        super().__init__(
            provider_name=provider_name,
            base_url=base_url,
            api_key=api_key,
            timeout_s=timeout_s,
            transport=transport,
        )
        self.supports_json_schema = supports_json_schema

    def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        json_mode: bool = False,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        seed: int | None = None,
    ) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        messages: list[dict[str, str]] = []
        if system.strip():
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if json_schema is not None and self.supports_json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_response",
                    "strict": False,
                    "schema": json_schema,
                },
            }
        elif json_mode or json_schema is not None:
            payload["response_format"] = {"type": "json_object"}

        started = time.perf_counter()
        try:
            with self._build_client() as client:
                resp = client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise Timeout(
                f"{self.provider_name} request timed out after {self.timeout_s}s.",
                provider=self.provider_name,
                model=model,
            ) from exc
        except httpx.HTTPError as exc:
            raise ServerError(
                f"{self.provider_name} transport error: {exc}",
                provider=self.provider_name,
                model=model,
            ) from exc

        latency_ms = max(0, int((time.perf_counter() - started) * 1000))
        if resp.status_code >= 400:
            raise _map_http_error(provider=self.provider_name, model=model, resp=resp)

        try:
            data = resp.json()
        except Exception as exc:
            raise MalformedResponse(
                f"{self.provider_name} returned non-JSON HTTP body.",
                provider=self.provider_name,
                model=model,
                http_status=resp.status_code,
            ) from exc

        choices = data.get("choices") or []
        if not choices:
            raise MalformedResponse(
                f"{self.provider_name} returned no choices.",
                provider=self.provider_name,
                model=model,
                http_status=resp.status_code,
            )
        choice = choices[0]
        message = choice.get("message") or {}
        text = str(message.get("content") or "").strip()
        finish_reason = str(choice.get("finish_reason") or "stop")
        usage = data.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens") or 0)
        output_tokens = int(usage.get("completion_tokens") or 0)

        return LLMResponse(
            text=text,
            parsed_json=None,
            provider=self.provider_name,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
            raw_status=resp.status_code,
            rate_limit_headers=_extract_rate_limit_headers(resp.headers),
        )

    def list_models(self) -> list[str]:
        url = f"{self.base_url}/models"
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            with self._build_client() as client:
                resp = client.get(url, headers=headers)
        except httpx.TimeoutException as exc:
            raise Timeout(f"{self.provider_name} list_models timed out.", provider=self.provider_name) from exc
        except httpx.HTTPError as exc:
            raise ServerError(
                f"{self.provider_name} list_models error: {exc}",
                provider=self.provider_name,
            ) from exc

        if resp.status_code >= 400:
            raise _map_http_error(provider=self.provider_name, model="", resp=resp)
        data = resp.json()
        models = [
            str(item["id"])
            for item in (data.get("data") or [])
            if isinstance(item, dict) and item.get("id")
        ]
        return sorted(models)


def build_adapter(
    *,
    provider_name: str,
    base_url: str,
    api_key: str,
    timeout_s: float = 30.0,
    transport: httpx.BaseTransport | None = None,
) -> BaseProviderAdapter:
    if provider_name == "gemini":
        return GeminiAdapter(
            provider_name=provider_name,
            base_url=base_url,
            api_key=api_key,
            timeout_s=timeout_s,
            transport=transport,
        )
    return OpenAICompatibleAdapter(
        provider_name=provider_name,
        base_url=base_url,
        api_key=api_key,
        timeout_s=timeout_s,
        transport=transport,
    )
