"""Gateway orchestrator: kill switch, cascade, backoff, schema repair, and usage logging."""
from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

import httpx
import jsonschema
from django.conf import settings

from llm_gateway.adapters import BaseProviderAdapter, build_adapter
from llm_gateway.models import LLMProviderUsageLog, LLMSettings
from llm_gateway.reliability import (
    CircuitBreakerRegistry,
    ModelCooldownRegistry,
    TokenBucketLimiter,
    check_daily_budget,
)
from llm_gateway.security import UNTRUSTED_DATA_SYSTEM_PREAMBLE, get_gateway_logger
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

logger = get_gateway_logger("llm_gateway.orchestrator")

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)

DEFAULT_CIRCUIT_BREAKERS = CircuitBreakerRegistry()
DEFAULT_MODEL_COOLDOWNS = ModelCooldownRegistry()
DEFAULT_RATE_LIMITER = TokenBucketLimiter()


@dataclass(frozen=True)
class ModelCandidate:
    provider: str
    model: str
    family: str
    base_url: str
    rpm: int
    api_key: str


def is_gateway_enabled() -> tuple[bool, bool, bool]:
    """Return (env_enabled, db_enabled, effective_enabled)."""
    env_enabled = bool(getattr(settings, "LLM_ENABLED", False))
    db_enabled = bool(LLMSettings.get_solo().enabled)
    return env_enabled, db_enabled, (env_enabled and db_enabled)


def _extract_json_object(raw_text: str) -> Any:
    stripped = (raw_text or "").strip()
    m = _FENCE_RE.match(stripped)
    if m:
        stripped = m.group(1).strip()
    return json.loads(stripped)


def _validate_structured(raw_text: str, json_schema: dict[str, Any] | None) -> Any:
    parsed = _extract_json_object(raw_text)
    if json_schema is not None:
        jsonschema.validate(instance=parsed, schema=json_schema)
    return parsed


def _log_usage(
    *,
    provider: str,
    model: str,
    role: str,
    prompt_version: str,
    job_ref: str | None,
    success: bool,
    http_status: int | None,
    error_type: str,
    latency_ms: int,
    input_tokens: int,
    output_tokens: int,
    retry_count: int,
) -> None:
    LLMProviderUsageLog.objects.create(
        provider=provider,
        model=model,
        role=role,
        prompt_version=prompt_version,
        job_ref=job_ref,
        success=success,
        http_status=http_status,
        error_type=error_type,
        latency_ms=max(0, int(latency_ms)),
        input_tokens=max(0, int(input_tokens)),
        output_tokens=max(0, int(output_tokens)),
        retry_count=max(0, int(retry_count)),
    )


def resolve_candidates(
    role: str,
    *,
    exclude_families: tuple[str, ...] | list[str] = (),
    circuit_breakers: CircuitBreakerRegistry = DEFAULT_CIRCUIT_BREAKERS,
    model_cooldowns: ModelCooldownRegistry = DEFAULT_MODEL_COOLDOWNS,
) -> list[ModelCandidate]:
    """Build ordered eligible (provider, model) candidates for *role*."""
    providers_cfg: dict[str, Any] = getattr(settings, "LLM_PROVIDERS", {}) or {}
    role_orders: dict[str, list[str]] = getattr(settings, "LLM_ROLE_PROVIDER_ORDER", {}) or {}
    provider_order = role_orders.get(role) or list(providers_cfg.keys())
    excluded = {str(f).strip().lower() for f in (exclude_families or ()) if str(f).strip()}

    candidates: list[ModelCandidate] = []
    for provider_name in provider_order:
        cfg = providers_cfg.get(provider_name)
        if not cfg:
            continue
        key_env = str(cfg.get("key_env") or "")
        api_key = (os.getenv(key_env, "") if key_env else "").strip()
        if not api_key:
            logger.info("Skipping LLM provider '%s': API key env '%s' is empty.", provider_name, key_env)
            continue

        if not circuit_breakers.allow_request(provider_name):
            logger.warning("Skipping LLM provider '%s': circuit breaker is open.", provider_name)
            continue

        role_models = (cfg.get("roles") or {}).get(role) or []
        base_url = str(cfg.get("base_url") or "")
        rpm = int(cfg.get("rpm") or 0)

        for spec in role_models:
            if isinstance(spec, dict):
                model_id = str(spec.get("id") or "").strip()
                family = str(spec.get("family") or provider_name).strip().lower()
            else:
                model_id = str(spec).strip()
                family = provider_name.lower()
            if not model_id:
                continue
            if family in excluded:
                continue
            if model_cooldowns.is_unavailable(provider_name, model_id):
                continue
            candidates.append(
                ModelCandidate(
                    provider=provider_name,
                    model=model_id,
                    family=family,
                    base_url=base_url,
                    rpm=rpm,
                    api_key=api_key,
                )
            )
    return candidates


def _looks_like_reasoning_json_truncation(exc: BadRequest) -> bool:
    msg = (exc.message or "").lower()
    return (
        "failed to validate json" in msg
        or "failed_generation" in msg
        or ("json" in msg and ("max_tokens" in msg or "length" in msg or "truncat" in msg))
    )


def _response_truncated_for_reasoning(resp: LLMResponse) -> bool:
    if resp.finish_reason == "length":
        return True
    if not (resp.text or "").strip():
        return True
    return False


def complete(
    role: str,
    system: str,
    user: str,
    json_schema: dict[str, Any] | None = None,
    exclude_families: tuple[str, ...] | list[str] = (),
    prompt_version: str = "v1",
    job_ref: str | None = None,
    *,
    json_mode: bool = False,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    seed: int | None = None,
    bypass_kill_switch: bool = False,
    transport_factory: Callable[[str], httpx.BaseTransport | None] | None = None,
    circuit_breakers: CircuitBreakerRegistry = DEFAULT_CIRCUIT_BREAKERS,
    model_cooldowns: ModelCooldownRegistry = DEFAULT_MODEL_COOLDOWNS,
    rate_limiter: TokenBucketLimiter = DEFAULT_RATE_LIMITER,
    sleep_fn: Callable[[float], None] = time.sleep,
    jitter_rng: Callable[[float, float], float] = random.uniform,
) -> LLMResponse:
    """Execute a resilient, schema-checked LLM completion across eligible providers."""
    if not bypass_kill_switch:
        env_on, db_on, effective_on = is_gateway_enabled()
        if not effective_on:
            raise LLMDisabledError(
                f"LLM gateway is disabled (env LLM_ENABLED={env_on}, db LLMSettings.enabled={db_on})."
            )

    check_daily_budget()

    candidates = resolve_candidates(
        role,
        exclude_families=exclude_families,
        circuit_breakers=circuit_breakers,
        model_cooldowns=model_cooldowns,
    )
    if not candidates:
        raise NoEligibleModel(
            f"No eligible LLM models found for role={role!r} with exclude_families={tuple(exclude_families)!r}."
        )

    full_system = (
        f"{UNTRUSTED_DATA_SYSTEM_PREAMBLE}\n\n{system}".strip()
        if UNTRUSTED_DATA_SYSTEM_PREAMBLE not in system
        else system
    )
    timeout_s = float(getattr(settings, "LLM_REQUEST_TIMEOUT_S", 30.0))
    max_retries = max(0, int(getattr(settings, "LLM_MAX_RETRIES", 2)))
    need_json = bool(json_mode or json_schema is not None)

    last_error: Exception | None = None

    for cand in candidates:
        if circuit_breakers.is_open(cand.provider):
            continue

        transport = transport_factory(cand.provider) if transport_factory else None
        adapter: BaseProviderAdapter = build_adapter(
            provider_name=cand.provider,
            base_url=cand.base_url,
            api_key=cand.api_key,
            timeout_s=timeout_s,
            transport=transport,
        )

        # For adapters without native json_schema enforcement, include schema contract in system prompt
        effective_system = full_system
        if json_schema is not None and not adapter.supports_json_schema:
            effective_system = (
                f"{full_system}\n\nReturn valid JSON matching this JSON Schema:\n"
                f"{json.dumps(json_schema, separators=(',', ':'))}"
            )

        move_to_next_candidate = False
        current_max_tokens = int(max_tokens)
        reasoning_cap = max(current_max_tokens, int(getattr(settings, "LLM_REASONING_MAX_TOKENS_CAP", 4096)))
        budget_doubled_once = False

        for attempt in range(max_retries + 1):
            try:
                rate_limiter.acquire(cand.provider, cand.rpm, wait=True)
            except RateLimited as rl_exc:
                _log_usage(
                    provider=cand.provider,
                    model=cand.model,
                    role=role,
                    prompt_version=prompt_version,
                    job_ref=job_ref,
                    success=False,
                    http_status=None,
                    error_type="RateLimitedLocal",
                    latency_ms=0,
                    input_tokens=0,
                    output_tokens=0,
                    retry_count=attempt,
                )
                last_error = rl_exc
                move_to_next_candidate = True
                break

            try:
                resp = adapter.complete(
                    model=cand.model,
                    system=effective_system,
                    user=user,
                    json_mode=need_json,
                    json_schema=json_schema,
                    max_tokens=current_max_tokens,
                    temperature=temperature,
                    seed=seed,
                )
            except AuthError as exc:
                _log_usage(
                    provider=cand.provider,
                    model=cand.model,
                    role=role,
                    prompt_version=prompt_version,
                    job_ref=job_ref,
                    success=False,
                    http_status=exc.http_status,
                    error_type="AuthError",
                    latency_ms=0,
                    input_tokens=0,
                    output_tokens=0,
                    retry_count=attempt,
                )
                circuit_breakers.record_failure(cand.provider, immediate_open=True)
                last_error = exc
                move_to_next_candidate = True
                break
            except ModelNotFound as exc:
                _log_usage(
                    provider=cand.provider,
                    model=cand.model,
                    role=role,
                    prompt_version=prompt_version,
                    job_ref=job_ref,
                    success=False,
                    http_status=exc.http_status,
                    error_type="ModelNotFound",
                    latency_ms=0,
                    input_tokens=0,
                    output_tokens=0,
                    retry_count=attempt,
                )
                model_cooldowns.mark_unavailable(cand.provider, cand.model)
                last_error = exc
                move_to_next_candidate = True
                break
            except BadRequest as exc:
                _log_usage(
                    provider=cand.provider,
                    model=cand.model,
                    role=role,
                    prompt_version=prompt_version,
                    job_ref=job_ref,
                    success=False,
                    http_status=exc.http_status,
                    error_type="BadRequest",
                    latency_ms=0,
                    input_tokens=0,
                    output_tokens=0,
                    retry_count=attempt,
                )
                if need_json and not budget_doubled_once and _looks_like_reasoning_json_truncation(exc):
                    doubled = min(current_max_tokens * 2, reasoning_cap)
                    if doubled > current_max_tokens:
                        logger.warning(
                            "Reasoning/JSON budget likely exhausted on %s (%s); retrying once with max_tokens=%d.",
                            cand.model,
                            exc.message,
                            doubled,
                        )
                        current_max_tokens = doubled
                        budget_doubled_once = True
                        continue
                last_error = exc
                move_to_next_candidate = True
                break
            except (RateLimited, ServerError, Timeout) as exc:
                _log_usage(
                    provider=cand.provider,
                    model=cand.model,
                    role=role,
                    prompt_version=prompt_version,
                    job_ref=job_ref,
                    success=False,
                    http_status=exc.http_status,
                    error_type=type(exc).__name__,
                    latency_ms=0,
                    input_tokens=0,
                    output_tokens=0,
                    retry_count=attempt,
                )
                circuit_breakers.record_failure(cand.provider)
                last_error = exc
                if attempt < max_retries and not circuit_breakers.is_open(cand.provider):
                    cap = 0.5 * (2**attempt)
                    jitter_delay = max(0.0, float(jitter_rng(0.0, cap)))
                    retry_after = exc.retry_after if isinstance(exc, RateLimited) and exc.retry_after else 0.0
                    sleep_fn(max(retry_after, jitter_delay))
                    continue
                move_to_next_candidate = True
                break
            except MalformedResponse as exc:
                _log_usage(
                    provider=cand.provider,
                    model=cand.model,
                    role=role,
                    prompt_version=prompt_version,
                    job_ref=job_ref,
                    success=False,
                    http_status=exc.http_status,
                    error_type="MalformedResponse",
                    latency_ms=0,
                    input_tokens=0,
                    output_tokens=0,
                    retry_count=attempt,
                )
                circuit_breakers.record_failure(cand.provider)
                last_error = exc
                move_to_next_candidate = True
                break

            # HTTP call succeeded
            circuit_breakers.record_success(cand.provider)

            if not need_json:
                _log_usage(
                    provider=cand.provider,
                    model=cand.model,
                    role=role,
                    prompt_version=prompt_version,
                    job_ref=job_ref,
                    success=True,
                    http_status=resp.raw_status,
                    error_type="",
                    latency_ms=resp.latency_ms,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    retry_count=attempt,
                )
                return LLMResponse(
                    text=resp.text,
                    parsed_json=None,
                    provider=resp.provider,
                    model=resp.model,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    latency_ms=resp.latency_ms,
                    finish_reason=resp.finish_reason,
                    raw_status=resp.raw_status,
                    family=cand.family,
                    rate_limit_headers=resp.rate_limit_headers,
                )

            # If a reasoning model exhausted max_tokens before emitting valid JSON, double once before repair
            if need_json and not budget_doubled_once and _response_truncated_for_reasoning(resp):
                doubled = min(current_max_tokens * 2, reasoning_cap)
                if doubled > current_max_tokens:
                    logger.warning(
                        "Truncated/empty JSON response on %s (finish_reason=%s); retrying once with max_tokens=%d.",
                        cand.model,
                        resp.finish_reason,
                        doubled,
                    )
                    current_max_tokens = doubled
                    budget_doubled_once = True
                    rate_limiter.acquire(cand.provider, cand.rpm, wait=True)
                    try:
                        resp = adapter.complete(
                            model=cand.model,
                            system=effective_system,
                            user=user,
                            json_mode=need_json,
                            json_schema=json_schema,
                            max_tokens=current_max_tokens,
                            temperature=temperature,
                            seed=seed,
                        )
                    except BadRequest as doubled_err:
                        last_error = doubled_err
                        move_to_next_candidate = True
                        break

            # Structured JSON parse & jsonschema validation + ONE repair retry
            try:
                parsed = _validate_structured(resp.text, json_schema)
            except (json.JSONDecodeError, jsonschema.ValidationError) as val_err:
                _log_usage(
                    provider=cand.provider,
                    model=cand.model,
                    role=role,
                    prompt_version=prompt_version,
                    job_ref=job_ref,
                    success=False,
                    http_status=resp.raw_status,
                    error_type="SchemaValidationError",
                    latency_ms=resp.latency_ms,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    retry_count=attempt,
                )
                repair_prompt = (
                    "Your previous JSON output failed validation.\n"
                    f"Validation error: {val_err}\n\n"
                    f"Invalid output:\n{resp.text}\n\n"
                    "Return ONLY corrected valid JSON matching the requested schema."
                )
                rate_limiter.acquire(cand.provider, cand.rpm, wait=True)
                try:
                    repair_resp = adapter.complete(
                        model=cand.model,
                        system=effective_system,
                        user=repair_prompt,
                        json_mode=True,
                        json_schema=json_schema,
                        max_tokens=current_max_tokens,
                        temperature=0.1,
                        seed=seed,
                    )
                except LLMError as repair_http_err:
                    _log_usage(
                        provider=cand.provider,
                        model=cand.model,
                        role=role,
                        prompt_version=prompt_version,
                        job_ref=job_ref,
                        success=False,
                        http_status=repair_http_err.http_status,
                        error_type=type(repair_http_err).__name__,
                        latency_ms=0,
                        input_tokens=0,
                        output_tokens=0,
                        retry_count=attempt + 1,
                    )
                    raise MalformedResponse(
                        f"JSON repair retry failed: {repair_http_err}",
                        provider=cand.provider,
                        model=cand.model,
                        http_status=repair_http_err.http_status,
                    ) from repair_http_err

                try:
                    repaired_parsed = _validate_structured(repair_resp.text, json_schema)
                except (json.JSONDecodeError, jsonschema.ValidationError) as second_err:
                    _log_usage(
                        provider=cand.provider,
                        model=cand.model,
                        role=role,
                        prompt_version=prompt_version,
                        job_ref=job_ref,
                        success=False,
                        http_status=repair_resp.raw_status,
                        error_type="MalformedResponse",
                        latency_ms=repair_resp.latency_ms,
                        input_tokens=repair_resp.input_tokens,
                        output_tokens=repair_resp.output_tokens,
                        retry_count=attempt + 1,
                    )
                    raise MalformedResponse(
                        f"JSON validation failed after repair retry: {second_err}",
                        provider=cand.provider,
                        model=cand.model,
                        http_status=repair_resp.raw_status,
                    ) from second_err

                _log_usage(
                    provider=cand.provider,
                    model=cand.model,
                    role=role,
                    prompt_version=prompt_version,
                    job_ref=job_ref,
                    success=True,
                    http_status=repair_resp.raw_status,
                    error_type="",
                    latency_ms=repair_resp.latency_ms,
                    input_tokens=repair_resp.input_tokens,
                    output_tokens=repair_resp.output_tokens,
                    retry_count=attempt + 1,
                )
                return LLMResponse(
                    text=repair_resp.text,
                    parsed_json=repaired_parsed,
                    provider=repair_resp.provider,
                    model=repair_resp.model,
                    input_tokens=repair_resp.input_tokens,
                    output_tokens=repair_resp.output_tokens,
                    latency_ms=repair_resp.latency_ms,
                    finish_reason=repair_resp.finish_reason,
                    raw_status=repair_resp.raw_status,
                    family=cand.family,
                    rate_limit_headers=repair_resp.rate_limit_headers,
                )

            _log_usage(
                provider=cand.provider,
                model=cand.model,
                role=role,
                prompt_version=prompt_version,
                job_ref=job_ref,
                success=True,
                http_status=resp.raw_status,
                error_type="",
                latency_ms=resp.latency_ms,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                retry_count=attempt,
            )
            return LLMResponse(
                text=resp.text,
                parsed_json=parsed,
                provider=resp.provider,
                model=resp.model,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                latency_ms=resp.latency_ms,
                finish_reason=resp.finish_reason,
                raw_status=resp.raw_status,
                family=cand.family,
                rate_limit_headers=resp.rate_limit_headers,
            )

        if move_to_next_candidate:
            continue

    if last_error is not None:
        raise last_error
    raise NoEligibleModel(
        f"All candidate models exhausted or circuit-open for role={role!r}."
    )
