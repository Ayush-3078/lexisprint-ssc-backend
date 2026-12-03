"""Diagnostic management command for LLM provider keys, models, and live pings."""
from __future__ import annotations

import json
import os
from typing import Any, Callable

import httpx
from django.conf import settings
from django.core.management.base import BaseCommand

from llm_gateway.adapters import build_adapter
from llm_gateway.orchestrator import is_gateway_enabled
from llm_gateway.security import redact_secrets
from llm_gateway.types import LLMError

ROLES = ("generator", "verifier", "fast")


def _extract_model_ids(provider_cfg: dict[str, Any]) -> list[str]:
    seen: list[str] = []
    roles = provider_cfg.get("roles") or {}
    for role in ROLES:
        for spec in roles.get(role) or []:
            mid = str(spec.get("id") if isinstance(spec, dict) else spec).strip()
            if mid and mid not in seen:
                seen.append(mid)
    return seen


class Command(BaseCommand):
    help = "Inspect LLM provider configuration, list remote models, and optionally ping models."

    def __init__(
        self,
        *args,
        transport_factory: Callable[[str], httpx.BaseTransport | None] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._transport_factory = transport_factory

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--list-models",
            action="store_true",
            help="Call each key-bearing provider's /models endpoint and compare configured models.",
        )
        parser.add_argument(
            "--ping",
            action="store_true",
            help="Send one minimal JSON-mode ping to each configured model (bypasses LLM_ENABLED kill switch).",
        )

    def handle(self, *args, **options) -> None:
        providers_cfg: dict[str, Any] = getattr(settings, "LLM_PROVIDERS", {}) or {}
        env_on, db_on, effective_on = is_gateway_enabled()
        timeout_s = float(getattr(settings, "LLM_REQUEST_TIMEOUT_S", 30.0))

        self.stdout.write("=== LLM Gateway Status ===")
        self.stdout.write(
            f"Flags: env LLM_ENABLED={env_on} | db LLMSettings.enabled={db_on} | effective_enabled={effective_on}"
        )
        self.stdout.write(
            f"Caps: daily_requests={getattr(settings, 'LLM_DAILY_REQUEST_CAP', 200)} | "
            f"daily_tokens={getattr(settings, 'LLM_DAILY_TOKEN_CAP', 500000)} | "
            f"timeout_s={timeout_s} | max_retries={getattr(settings, 'LLM_MAX_RETRIES', 2)}"
        )

        key_bearing: list[tuple[str, dict[str, Any], str]] = []
        for pname, cfg in providers_cfg.items():
            key_env = str(cfg.get("key_env") or "")
            key_val = (os.getenv(key_env, "") if key_env else "").strip()
            has_key = bool(key_val)
            if has_key:
                key_bearing.append((pname, cfg, key_val))

            self.stdout.write(
                f"\n[{pname}] {key_env}: {'yes' if has_key else 'no'} | "
                f"base_url={cfg.get('base_url')} | rpm={cfg.get('rpm')}"
            )
            roles = cfg.get("roles") or {}
            for role in ROLES:
                specs = roles.get(role) or []
                formatted = ", ".join(
                    f"{s['id']} ({s['family']})" if isinstance(s, dict) else str(s)
                    for s in specs
                )
                self.stdout.write(f"  {role}: {formatted or '(none configured)'}")

        if options["list_models"]:
            self.stdout.write("\n=== Remote Model Discovery (--list-models) ===")
            if not key_bearing:
                self.stdout.write("No providers have an API key configured.")
            for pname, cfg, key_val in key_bearing:
                transport = self._transport_factory(pname) if self._transport_factory else None
                adapter = build_adapter(
                    provider_name=pname,
                    base_url=str(cfg.get("base_url") or ""),
                    api_key=key_val,
                    timeout_s=timeout_s,
                    transport=transport,
                )
                try:
                    available = adapter.list_models()
                except LLMError as exc:
                    self.stderr.write(
                        f"[{pname}] list_models error: {type(exc).__name__} ({redact_secrets(exc.message)})"
                    )
                    continue

                avail_set = set(available)
                configured = _extract_model_ids(cfg)
                self.stdout.write(f"\n[{pname}] total_available={len(available)}")
                if configured:
                    for mid in configured:
                        status_word = "EXISTS" if mid in avail_set else "MISSING"
                        self.stdout.write(f"  configured {mid}: {status_word}")
                else:
                    self.stdout.write("  configured models: (none configured in env)")
                self.stdout.write(f"  first 30 available: {available[:30]}")

        if options["ping"]:
            self.stdout.write("\n=== Live Model Ping (--ping) ===")
            self.stdout.write(
                "NOTICE: --ping explicitly bypasses LLM_ENABLED / LLMSettings kill switch for diagnostics only."
            )
            if not key_bearing:
                self.stdout.write("No providers have an API key configured.")
                return

            rows: list[tuple[str, str, str, str, str, str, str]] = []
            for pname, cfg, key_val in key_bearing:
                configured = _extract_model_ids(cfg)
                if not configured:
                    rows.append((pname, "(none configured)", "no", "-", "-", "no", "-"))
                    continue
                transport = self._transport_factory(pname) if self._transport_factory else None
                adapter = build_adapter(
                    provider_name=pname,
                    base_url=str(cfg.get("base_url") or ""),
                    api_key=key_val,
                    timeout_s=timeout_s,
                    transport=transport,
                )
                for mid in configured:
                    try:
                        resp = adapter.complete(
                            model=mid,
                            system='Respond with JSON only: {"ok": true}',
                            user='Return {"ok": true}',
                            json_mode=True,
                            max_tokens=32,
                            temperature=0.2,
                        )
                        parsed_ok = "yes"
                        try:
                            json.loads(resp.text)
                        except Exception:
                            parsed_ok = "no"
                        rl_hdrs = (
                            ",".join(f"{k}={v}" for k, v in sorted(resp.rate_limit_headers.items()))
                            or "none"
                        )
                        rows.append(
                            (
                                pname,
                                mid,
                                "yes",
                                str(resp.raw_status),
                                f"{resp.latency_ms}ms",
                                parsed_ok,
                                rl_hdrs,
                            )
                        )
                    except LLMError as exc:
                        rows.append(
                            (
                                pname,
                                mid,
                                "no" if exc.http_status is None else "yes",
                                str(exc.http_status or type(exc).__name__),
                                "-",
                                "no",
                                type(exc).__name__,
                            )
                        )

            self.stdout.write(
                "provider | model | reachable | status | latency | json_parsed | rate_limit_headers"
            )
            self.stdout.write("-" * 88)
            for r in rows:
                self.stdout.write(" | ".join(r))
