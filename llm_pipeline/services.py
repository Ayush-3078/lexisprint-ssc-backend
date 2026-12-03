"""Core orchestration services for staging, validating, verifying, and promoting LLM vocabulary items."""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from django.conf import settings
from django.db import transaction
from django.db.models import Count, Sum
from django.utils import timezone

from llm_gateway.models import LLMProviderUsageLog
from llm_gateway.orchestrator import complete, is_gateway_enabled, resolve_candidates
from llm_gateway.security import UNTRUSTED_DATA_SYSTEM_PREAMBLE, wrap_untrusted
from llm_gateway.types import LLMDisabledError, LLMError, NoEligibleModel, RateLimited
from llm_pipeline.models import LLMCandidate, LLMGenerationJob, LLMPromotionAuditLog
from llm_pipeline.prompts import (
    PROMPT_VERSION,
    V1_PROMPT_VERSION,
    build_enrichment_schema,
    get_prompt,
    get_schema,
    load_prompt,
    load_schema,
)
from llm_pipeline.state_machine import IllegalStateTransition, transition_candidate
from llm_pipeline.validators import (
    ValidationResult,
    load_known_pos_index,
    validate_candidate_against_db,
    validate_candidate_payload,
)
from vocab.models import VocabItem
from vocab.services.importer import make_vocab_slug, upsert_validated_row
from vocab.utils import build_search_text, normalize_headword

ENRICHMENT_CANDIDATE_FIELDS: tuple[str, ...] = (
    "simple_explanation",
    "hindi_gloss",
    "mnemonic",
    "usage_note",
    "ai_exam_relevance",
    "ai_relevance_note",
)


class ConcurrentJobError(ValueError):
    """Raised when an active RUNNING job already exists for the same track and difficulty."""


def _topic_plan_path() -> Path:
    return Path(settings.BASE_DIR) / "data" / "llm" / "topic_plan.json"


def _golden_set_path() -> Path:
    return Path(settings.BASE_DIR) / "data" / "llm" / "golden_set.json"


def load_topic_plan() -> dict[str, Any]:
    path = _topic_plan_path()
    if not path.is_file():
        raise FileNotFoundError(f"Topic plan not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_golden_set() -> list[dict[str, Any]]:
    path = _golden_set_path()
    if not path.is_file():
        raise FileNotFoundError(f"Golden set not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data.get("cases") if isinstance(data, dict) else data
    if not isinstance(cases, list):
        raise ValueError("golden_set.json must contain a 'cases' list.")
    return cases


def trusted_vocab_queryset():
    """Return ONLY trusted VocabItems eligible for prompt context (never user_custom)."""
    return VocabItem.objects.filter(
        content_source__in=[
            VocabItem.ContentSource.CURATED,
            VocabItem.ContentSource.LLM_PROMOTED,
        ]
    )


def _require_effective_kill_switch() -> None:
    env_enabled, db_enabled, effective = is_gateway_enabled()
    if not effective:
        raise LLMDisabledError(
            "LLM pipeline live call blocked: kill switch is OFF "
            f"(LLM_ENABLED={env_enabled}, LLMSettings.enabled={db_enabled})."
        )


def _normalize_candidate_item_payload(
    raw: dict[str, Any], *, default_item_type: str, default_difficulty: int | None
) -> dict[str, Any]:
    item = dict(raw)
    if not item.get("item_type"):
        item["item_type"] = default_item_type
    if item.get("difficulty") in (None, "") and default_difficulty is not None:
        item["difficulty"] = default_difficulty
    examples = item.get("example_sentences") or []
    if isinstance(examples, list) and examples and not item.get("example_sentence"):
        item["example_sentence"] = examples[0]
    elif item.get("example_sentence") and not examples:
        item["example_sentences"] = [item["example_sentence"]]
    item.setdefault("synonyms", [])
    item.setdefault("antonyms", [])
    item.setdefault("simple_explanation", "")
    item.setdefault("hindi_gloss", "")
    item.setdefault("mnemonic", "")
    item.setdefault("usage_note", "")
    item.setdefault("phonetic", "")
    item.setdefault("emoji", "")
    item.setdefault("ai_exam_relevance", VocabItem.AiExamRelevance.UNASSESSED)
    item.setdefault("ai_relevance_note", "")
    return item


def _format_few_shot_examples(item_type: str, difficulty: int | None) -> list[dict[str, Any]]:
    qs = trusted_vocab_queryset().filter(item_type=item_type)
    if difficulty is not None:
        near = qs.filter(difficulty=difficulty).order_by("id")[:3]
        rows = list(near)
        if not rows:
            rows = list(qs.order_by("id")[:3])
    else:
        rows = list(qs.order_by("id")[:3])

    examples: list[dict[str, Any]] = []
    for row in rows:
        examples.append(
            {
                "headword": row.headword,
                "item_type": row.item_type,
                "part_of_speech": row.part_of_speech,
                "meaning": row.meaning,
                "simple_explanation": row.simple_explanation,
                "hindi_gloss": row.hindi_gloss,
                "synonyms": row.synonyms,
                "antonyms": row.antonyms,
                "example_sentences": row.example_sentences or ([row.example_sentence] if row.example_sentence else []),
                "usage_note": row.usage_note,
                "difficulty": row.difficulty,
            }
        )
    return examples


def _trusted_exclusion_headwords(item_type: str, job: LLMGenerationJob | None = None) -> list[str]:
    trusted_hws = list(
        trusted_vocab_queryset()
        .filter(item_type=item_type)
        .order_by("-id")
        .values_list("headword", flat=True)[:200]
    )
    staged_qs = LLMCandidate.objects.filter(
        item_type=item_type,
        state__in=[
            LLMCandidate.State.DRAFTED,
            LLMCandidate.State.DET_PASSED,
            LLMCandidate.State.VERIFYING,
            LLMCandidate.State.NEEDS_HUMAN_REVIEW,
            LLMCandidate.State.APPROVED,
            LLMCandidate.State.PROMOTED,
        ],
    )
    if job is not None:
        staged_qs = staged_qs | LLMCandidate.objects.filter(job=job)
    staged_hws = list(staged_qs.order_by("-id").values_list("headword", flat=True)[:100])

    seen: set[str] = set()
    ordered: list[str] = []
    for hw in [*trusted_hws, *staged_hws]:
        key = normalize_headword(hw)
        if key and key not in seen:
            seen.add(key)
            ordered.append(hw)
    return ordered[:250]


def _apply_deterministic_validation(
    candidate: LLMCandidate,
    *,
    existing_items: list[tuple[int, str, str]],
    batch_headwords: list[tuple[str, str]],
    known_pos_by_word: dict[str, set[str]],
) -> ValidationResult:
    result = validate_candidate_payload(
        action_type=candidate.action_type,
        payload=candidate.payload,
        target_item=candidate.target_item,
        existing_items=existing_items,
        batch_headwords=batch_headwords,
        known_pos_by_word=known_pos_by_word,
    )
    candidate.deterministic_errors = list(result.errors)
    candidate.deterministic_warnings = list(result.warnings)
    if result.similar_matches:
        report = dict(candidate.verifier_report or {})
        report["similar_matches"] = result.similar_matches
        candidate.verifier_report = report

    target_state = (
        LLMCandidate.State.DET_PASSED
        if result.is_valid
        else LLMCandidate.State.DET_REJECTED
    )
    candidate.save(
        update_fields=[
            "deterministic_errors",
            "deterministic_warnings",
            "verifier_report",
            "updated_at",
        ]
    )
    transition_candidate(candidate, target_state)
    return result


def _acquire_or_create_job(
    *,
    job_type: str,
    target_track: str,
    target_difficulty: int | None,
    requested_count: int,
    theme: str = "",
    created_by=None,
    resume_job_id: int | None = None,
) -> LLMGenerationJob:
    with transaction.atomic():
        running_qs = LLMGenerationJob.objects.select_for_update().filter(
            job_type=job_type,
            target_track=target_track,
            target_difficulty=target_difficulty,
            status=LLMGenerationJob.Status.RUNNING,
        )
        if resume_job_id is not None:
            running_qs = running_qs.exclude(id=resume_job_id)
        if running_qs.exists():
            raise ConcurrentJobError(
                f"A RUNNING job already exists for job_type={job_type!r}, "
                f"track={target_track!r}, difficulty={target_difficulty!r}."
            )

        if resume_job_id is not None:
            job = LLMGenerationJob.objects.select_for_update().get(id=resume_job_id)
            if job.job_type != job_type:
                raise ValueError(
                    f"Job #{resume_job_id} has type {job.job_type}, expected {job_type}."
                )
            job.status = LLMGenerationJob.Status.RUNNING
            job.error_summary = ""
            if not job.started_at:
                job.started_at = timezone.now()
            job.save(update_fields=["status", "error_summary", "started_at", "updated_at"])
            return job

        return LLMGenerationJob.objects.create(
            job_type=job_type,
            target_track=target_track,
            target_difficulty=target_difficulty,
            theme=theme[:120],
            requested_count=requested_count,
            status=LLMGenerationJob.Status.RUNNING,
            prompt_version=PROMPT_VERSION,
            created_by=created_by,
            started_at=timezone.now(),
        )


def run_generation_job(
    *,
    track: str,
    difficulty: int,
    count: int = 8,
    batch_size: int = 8,
    subtopic: str = "",
    dry_run: bool = False,
    resume_job_id: int | None = None,
    created_by=None,
    gateway_complete: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Generate staged create_item candidates for an enabled track in topic_plan.json."""
    plan = load_topic_plan()
    tracks = plan.get("tracks") or {}
    if track not in tracks:
        raise ValueError(f"Unknown track '{track}'. Available: {sorted(tracks)}")
    track_cfg = tracks[track]
    if not track_cfg.get("enabled"):
        raise ValueError(f"Track '{track}' is disabled in topic_plan.json.")
    allowed_diffs = track_cfg.get("difficulties") or []
    if difficulty not in allowed_diffs:
        raise ValueError(
            f"Difficulty {difficulty} is not enabled for track '{track}' (allowed: {allowed_diffs})."
        )
    if count <= 0:
        raise ValueError("count must be positive.")

    item_type = str(track_cfg["item_type"])
    subtopics: list[str] = list(track_cfg.get("subtopics") or [track])
    chosen_subtopic = subtopic or subtopics[0]

    sys_prompt = load_prompt("generate_system.txt")
    user_tmpl = load_prompt("generate_user.txt")
    schema = load_schema("generate_schema.json")
    exclusions = _trusted_exclusion_headwords(item_type)
    few_shots = _format_few_shot_examples(item_type, difficulty)

    sample_user = user_tmpl.format(
        track=track,
        item_type=item_type,
        difficulty=difficulty,
        subtopic=chosen_subtopic,
        count=min(count, max(1, batch_size)),
        existing_headwords=", ".join(exclusions) or "(none)",
        few_shot_examples=json.dumps(few_shots, indent=2, ensure_ascii=False),
    )

    if dry_run:
        env_en, db_en, eff_en = is_gateway_enabled()
        candidates_cfg = resolve_candidates("generator")
        return {
            "dry_run": True,
            "track": track,
            "item_type": item_type,
            "difficulty": difficulty,
            "requested_count": count,
            "batch_size": max(1, min(batch_size, 15)),
            "planned_batches": math.ceil(count / max(1, min(batch_size, 15))),
            "subtopics": [subtopic] if subtopic else subtopics,
            "kill_switch": {
                "env_enabled": env_en,
                "db_enabled": db_en,
                "effective_enabled": eff_en,
            },
            "configured_generator_candidates": len(candidates_cfg),
            "exclusion_headword_count": len(exclusions),
            "few_shot_count": len(few_shots),
            "prompt_version": PROMPT_VERSION,
            "sample_system_prompt": sys_prompt,
            "sample_user_prompt": sample_user,
        }

    complete_fn = gateway_complete or complete
    if gateway_complete is None:
        _require_effective_kill_switch()

    job = _acquire_or_create_job(
        job_type=LLMGenerationJob.JobType.GENERATE_NEW,
        target_track=track,
        target_difficulty=difficulty,
        requested_count=count,
        theme=chosen_subtopic,
        created_by=created_by,
        resume_job_id=resume_job_id,
    )

    existing_items = list(VocabItem.objects.values_list("id", "headword", "item_type"))
    known_pos = load_known_pos_index()
    already_staged = list(
        job.candidates.values_list("headword", "item_type")
    )
    remaining = max(0, job.requested_count - len(already_staged))
    if resume_job_id is None:
        remaining = count

    created_count = 0
    det_passed = 0
    det_rejected = 0
    batch_idx = 0
    effective_batch = max(1, min(batch_size, 15))
    stopped_for_budget = False
    error_message = ""

    try:
        while remaining > 0:
            ask_n = min(effective_batch, remaining)
            subtopic_for_batch = subtopic or subtopics[batch_idx % len(subtopics)]
            batch_idx += 1

            exclusions = _trusted_exclusion_headwords(item_type, job=job)
            user_prompt = user_tmpl.format(
                track=track,
                item_type=item_type,
                difficulty=difficulty,
                subtopic=subtopic_for_batch,
                count=ask_n,
                existing_headwords=", ".join(exclusions) or "(none)",
                few_shot_examples=json.dumps(few_shots, indent=2, ensure_ascii=False),
            )

            resp = complete_fn(
                role="generator",
                system=sys_prompt,
                user=user_prompt,
                json_schema=schema,
                prompt_version=PROMPT_VERSION,
                job_ref=str(job.id),
                json_mode=True,
                max_tokens=2048,
                temperature=0.3,
            )

            job.total_requests += 1
            job.total_input_tokens += int(resp.input_tokens or 0)
            job.total_output_tokens += int(resp.output_tokens or 0)
            job.generator_provider = resp.provider
            job.generator_model = resp.model

            raw_obj = resp.parsed_json
            if isinstance(raw_obj, list):
                raw_items = raw_obj
            elif isinstance(raw_obj, dict) and isinstance(raw_obj.get("items"), list):
                raw_items = raw_obj["items"]
            else:
                raise ValueError("Generator response missing 'items' list.")

            if not raw_items:
                break

            with transaction.atomic():
                for raw_item in raw_items:
                    if not isinstance(raw_item, dict):
                        continue
                    norm_payload = _normalize_candidate_item_payload(
                        raw_item,
                        default_item_type=item_type,
                        default_difficulty=difficulty,
                    )
                    cand_hw = str(norm_payload.get("headword") or "").strip()[:255] or "(blank)"
                    cand_type = str(norm_payload.get("item_type") or item_type).strip().lower()[:20]

                    cand = LLMCandidate.objects.create(
                        job=job,
                        action_type=LLMCandidate.ActionType.CREATE_ITEM,
                        item_type=cand_type,
                        headword=cand_hw,
                        normalized_headword=normalize_headword(cand_hw),
                        payload=norm_payload,
                        state=LLMCandidate.State.DRAFTED,
                        generator_provider=resp.provider,
                        generator_model=resp.model,
                        generator_family=resp.family,
                    )
                    val_res = _apply_deterministic_validation(
                        cand,
                        existing_items=existing_items,
                        batch_headwords=already_staged,
                        known_pos_by_word=known_pos,
                    )
                    already_staged.append((cand.headword, cand.item_type))
                    created_count += 1
                    if val_res.is_valid:
                        det_passed += 1
                    else:
                        det_rejected += 1

            remaining = max(0, remaining - len(raw_items))
            job.save(
                update_fields=[
                    "total_requests",
                    "total_input_tokens",
                    "total_output_tokens",
                    "generator_provider",
                    "generator_model",
                    "updated_at",
                ]
            )
    except RateLimited as exc:
        stopped_for_budget = True
        error_message = str(exc)
    except LLMError as exc:
        error_message = str(exc)
        job.status = LLMGenerationJob.Status.FAILED
        job.error_summary = error_message[:1000]
        job.finished_at = timezone.now()
        job.refresh_state_counts(save=False)
        job.save()
        raise

    if stopped_for_budget:
        job.status = LLMGenerationJob.Status.BUDGET_STOPPED
        job.error_summary = error_message[:1000]
    else:
        job.status = LLMGenerationJob.Status.COMPLETED
        job.finished_at = timezone.now()
    job.refresh_state_counts(save=False)
    job.save()

    return {
        "dry_run": False,
        "job_id": job.id,
        "status": job.status,
        "track": track,
        "item_type": item_type,
        "difficulty": difficulty,
        "staged_count": created_count,
        "det_passed": det_passed,
        "det_rejected": det_rejected,
        "counts_by_state": job.counts_by_state,
        "error_summary": job.error_summary,
    }


def _missing_enrichment_fields(item: VocabItem, requested_fields: list[str] | None = None) -> list[str]:
    targets = requested_fields or list(ENRICHMENT_CANDIDATE_FIELDS)
    missing: list[str] = []
    for field_name in targets:
        if field_name == "ai_exam_relevance":
            if item.ai_exam_relevance == VocabItem.AiExamRelevance.UNASSESSED:
                missing.append(field_name)
        elif field_name == "example_sentences":
            if not item.example_sentences:
                missing.append(field_name)
        else:
            if not getattr(item, field_name, ""):
                missing.append(field_name)
    return missing


def run_enrichment_job(
    *,
    limit: int = 20,
    item_type: str | None = None,
    fields: list[str] | None = None,
    dry_run: bool = False,
    resume_job_id: int | None = None,
    created_by=None,
    gateway_complete: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Generate missing-field patch_item enrichment candidates for trusted VocabItems."""
    if limit <= 0:
        raise ValueError("limit must be positive.")

    qs = trusted_vocab_queryset().order_by("id")
    if item_type:
        qs = qs.filter(item_type=item_type)

    active_patch_item_ids = set(
        LLMCandidate.objects.filter(
            action_type=LLMCandidate.ActionType.PATCH_ITEM,
            target_item__isnull=False,
            state__in=[
                LLMCandidate.State.DRAFTED,
                LLMCandidate.State.DET_PASSED,
                LLMCandidate.State.VERIFYING,
                LLMCandidate.State.NEEDS_HUMAN_REVIEW,
                LLMCandidate.State.APPROVED,
            ],
        ).values_list("target_item_id", flat=True)
    )

    selected: list[tuple[VocabItem, list[str]]] = []
    for item in qs:
        if item.id in active_patch_item_ids:
            continue
        missing = _missing_enrichment_fields(item, fields)
        if missing:
            selected.append((item, missing))
        if len(selected) >= limit:
            break

    if dry_run:
        return {
            "dry_run": True,
            "eligible_items_found": len(selected),
            "sample_targets": [
                {"id": it.id, "headword": it.headword, "missing_fields": mf}
                for it, mf in selected[:5]
            ],
        }

    complete_fn = gateway_complete or complete
    if gateway_complete is None:
        _require_effective_kill_switch()

    track_label = item_type or "all"
    job = _acquire_or_create_job(
        job_type=LLMGenerationJob.JobType.ENRICH_EXISTING,
        target_track=track_label,
        target_difficulty=None,
        requested_count=len(selected),
        theme="missing_field_enrichment",
        created_by=created_by,
        resume_job_id=resume_job_id,
    )

    sys_prompt = load_prompt("enrich_system.txt")
    user_tmpl = load_prompt("enrich_user.txt")
    existing_items = list(VocabItem.objects.values_list("id", "headword", "item_type"))
    known_pos = load_known_pos_index()

    staged = 0
    det_passed = 0
    det_rejected = 0
    stopped_for_budget = False
    error_message = ""

    try:
        for item, missing in selected:
            patch_schema = build_enrichment_schema(missing)
            user_prompt = user_tmpl.format(
                missing_fields=", ".join(missing),
                headword=item.headword,
                item_type=item.item_type,
                part_of_speech=item.part_of_speech or "(unspecified)",
                meaning=item.meaning,
                synonyms=", ".join(item.synonyms or []) or "(none)",
                antonyms=", ".join(item.antonyms or []) or "(none)",
            )
            resp = complete_fn(
                role="generator",
                system=sys_prompt,
                user=user_prompt,
                json_schema=patch_schema,
                prompt_version=PROMPT_VERSION,
                job_ref=str(job.id),
                json_mode=True,
                max_tokens=1024,
                temperature=0.2,
            )

            job.total_requests += 1
            job.total_input_tokens += int(resp.input_tokens or 0)
            job.total_output_tokens += int(resp.output_tokens or 0)
            job.generator_provider = resp.provider
            job.generator_model = resp.model

            patch_payload = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}
            with transaction.atomic():
                cand = LLMCandidate.objects.create(
                    job=job,
                    action_type=LLMCandidate.ActionType.PATCH_ITEM,
                    target_item=item,
                    item_type=item.item_type,
                    headword=item.headword,
                    normalized_headword=normalize_headword(item.headword),
                    payload=patch_payload,
                    state=LLMCandidate.State.DRAFTED,
                    generator_provider=resp.provider,
                    generator_model=resp.model,
                    generator_family=resp.family,
                )
                val_res = _apply_deterministic_validation(
                    cand,
                    existing_items=existing_items,
                    batch_headwords=[],
                    known_pos_by_word=known_pos,
                )
                staged += 1
                if val_res.is_valid:
                    det_passed += 1
                else:
                    det_rejected += 1
    except RateLimited as exc:
        stopped_for_budget = True
        error_message = str(exc)
    except LLMError as exc:
        job.status = LLMGenerationJob.Status.FAILED
        job.error_summary = str(exc)[:1000]
        job.finished_at = timezone.now()
        job.refresh_state_counts(save=False)
        job.save()
        raise

    if stopped_for_budget:
        job.status = LLMGenerationJob.Status.BUDGET_STOPPED
        job.error_summary = error_message[:1000]
    else:
        job.status = LLMGenerationJob.Status.COMPLETED
        job.finished_at = timezone.now()
    job.refresh_state_counts(save=False)
    job.save()

    return {
        "dry_run": False,
        "job_id": job.id,
        "status": job.status,
        "staged_count": staged,
        "det_passed": det_passed,
        "det_rejected": det_rejected,
        "counts_by_state": job.counts_by_state,
        "error_summary": job.error_summary,
    }


def _audit_data_dir() -> Path:
    return Path(settings.BASE_DIR).parent / "docs" / "audit_data"


def _evaluate_candidate_with_verifier(
    *,
    payload: dict[str, Any],
    action_type: str,
    item_type: str,
    generator_family: str,
    job_ref: str,
    complete_fn: Callable[..., Any],
    prompt_version: str = "v2",
    seed: int | None = None,
    temperature: float = 0.1,
) -> tuple[dict[str, Any], float, Any]:
    sys_prompt = (
        f"{UNTRUSTED_DATA_SYSTEM_PREAMBLE}\n\n"
        f"{get_prompt('verify_system.txt', version=prompt_version)}"
    )
    user_tmpl = get_prompt("verify_user.txt", version=prompt_version)
    verify_schema = get_schema("verify_schema.json", version=prompt_version)
    wrapped = wrap_untrusted("candidate", json.dumps(payload, indent=2, ensure_ascii=False))
    user_prompt = user_tmpl.format(
        action_type=action_type,
        item_type=item_type,
        wrapped_candidate=wrapped,
    )
    exclude = (generator_family,) if generator_family else ()

    call_kwargs: dict[str, Any] = {
        "role": "verifier",
        "system": sys_prompt,
        "user": user_prompt,
        "json_schema": verify_schema,
        "exclude_families": exclude,
        "prompt_version": prompt_version,
        "job_ref": job_ref,
        "json_mode": True,
        "max_tokens": 1536,
        "temperature": temperature,
    }
    if seed is not None:
        call_kwargs["seed"] = int(seed)

    resp = complete_fn(**call_kwargs)
    report = dict(resp.parsed_json or {})
    report["prompt_version"] = prompt_version
    raw_score = float(report.get("overall_score", 0.0))
    normalized_score = max(0.0, min(1.0, raw_score / 10.0))
    return report, normalized_score, resp


def _apply_verifier_v2_annotations(
    cand: LLMCandidate,
    report: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Process v2 term_verdicts: remove wrong terms from review copy & highlight questionable terms."""
    removed_terms: list[dict[str, Any]] = []
    questionable_terms: list[dict[str, Any]] = []
    term_verdicts = report.get("term_verdicts") or []
    if not isinstance(term_verdicts, list):
        return removed_terms, questionable_terms

    warnings = list(cand.deterministic_warnings or [])
    payload = copy.deepcopy(cand.payload) if isinstance(cand.payload, dict) else {}
    mutated = False

    for tv in term_verdicts:
        if not isinstance(tv, dict):
            continue
        field = str(tv.get("field") or "").strip()
        term = str(tv.get("term") or "").strip()
        verdict = str(tv.get("verdict") or "").strip().lower()
        reason = str(tv.get("reason") or "").strip()
        if not term or field not in {"synonyms", "antonyms"}:
            continue

        if verdict == "wrong":
            if not mutated:
                report.setdefault("original_payload_snapshot", copy.deepcopy(cand.payload))
            if cand.action_type == LLMCandidate.ActionType.CREATE_ITEM and isinstance(payload.get(field), list):
                term_low = term.lower()
                before_list = list(payload[field])
                after_list = [x for x in before_list if str(x).strip().lower() != term_low]
                if len(after_list) != len(before_list):
                    payload[field] = after_list
                    mutated = True
            removed_terms.append({"field": field, "term": term, "reason": reason})
            msg = f"Verifier removed wrong {field} term {term!r}: {reason}"
            if msg not in warnings:
                warnings.append(msg)
        elif verdict == "questionable":
            questionable_terms.append({"field": field, "term": term, "reason": reason})
            msg = f"Verifier marked {field} term {term!r} questionable: {reason}"
            if msg not in warnings:
                warnings.append(msg)

    if mutated:
        cand.payload = payload
    cand.deterministic_warnings = warnings
    if removed_terms:
        report["removed_terms"] = removed_terms
    if questionable_terms:
        report["questionable_terms"] = questionable_terms
    return removed_terms, questionable_terms


def verify_candidates(
    *,
    job_id: int | None = None,
    candidate_ids: list[int] | None = None,
    limit: int = 50,
    prompt_version: str = "v2",
    dry_run: bool = False,
    gateway_complete: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run cross-family LLM verification on DET_PASSED candidates."""
    qs = LLMCandidate.objects.filter(state=LLMCandidate.State.DET_PASSED).order_by("id")
    if job_id is not None:
        qs = qs.filter(job_id=job_id)
    if candidate_ids is not None:
        qs = qs.filter(id__in=candidate_ids)
    targets = list(qs[:limit])

    if dry_run:
        return {
            "dry_run": True,
            "prompt_version": prompt_version,
            "eligible_count": len(targets),
            "candidate_ids": [c.id for c in targets[:10]],
        }

    complete_fn = gateway_complete or complete
    if gateway_complete is None:
        _require_effective_kill_switch()

    verified_count = 0
    needs_review_count = 0
    auto_approved_count = 0
    rejected_count = 0
    stopped_for_budget = False
    error_message = ""
    touched_jobs: set[int] = set()
    batch_scores_by_job: dict[int, list[float]] = {}
    rubber_stamp_jobs: list[int] = []

    for cand_ref in targets:
        with transaction.atomic():
            cand = LLMCandidate.objects.select_for_update().get(id=cand_ref.id)
            if cand.state != LLMCandidate.State.DET_PASSED:
                continue
            transition_candidate(cand, LLMCandidate.State.VERIFYING)

        try:
            report, score, resp = _evaluate_candidate_with_verifier(
                payload=cand.payload,
                action_type=cand.action_type,
                item_type=cand.item_type,
                generator_family=cand.generator_family,
                job_ref=str(cand.job_id),
                complete_fn=complete_fn,
                prompt_version=prompt_version,
            )
        except (NoEligibleModel, RateLimited, LLMError) as exc:
            # Revert VERIFYING -> DET_PASSED operationally if verifier could not run
            LLMCandidate.objects.filter(
                id=cand.id, state=LLMCandidate.State.VERIFYING
            ).update(state=LLMCandidate.State.DET_PASSED)
            if isinstance(exc, RateLimited):
                stopped_for_budget = True
                error_message = str(exc)
                break
            raise

        with transaction.atomic():
            cand = LLMCandidate.objects.select_for_update().get(id=cand.id)
            prior_similar = (cand.verifier_report or {}).get("similar_matches")
            if prior_similar:
                report["similar_matches"] = prior_similar

            removed_terms, questionable_terms = _apply_verifier_v2_annotations(cand, report)
            cand.verifier_provider = resp.provider
            cand.verifier_model = resp.model
            cand.prompt_version = prompt_version
            cand.verifier_score = score
            cand.verifier_report = report
            # Hindi gloss is ALWAYS treated as unverified until owner ticks the Admin checkbox
            cand.hindi_gloss_checked = False
            cand.save(
                update_fields=[
                    "payload",
                    "deterministic_warnings",
                    "verifier_provider",
                    "verifier_model",
                    "prompt_version",
                    "verifier_score",
                    "verifier_report",
                    "hindi_gloss_checked",
                    "updated_at",
                ]
            )

            critical_flags = [str(f).strip().lower() for f in (report.get("critical_flags") or []) if str(f).strip()]
            hindi_verdict = str(report.get("hindi_gloss_verdict") or "").strip().lower()
            pass_rec = bool(report.get("pass_recommendation"))
            auto_flag = bool(getattr(settings, "LLM_AUTO_APPROVE_ENRICHMENT", False))

            list_only_flags = {
                "antonym_mismatch",
                "synonym_mismatch",
                "nonsense_antonym",
                "imprecise_synonym",
                "tense_mismatch",
                "multi_word_term",
                "pos_mismatch",
            }
            has_severe_non_list_flag = bool(set(critical_flags) - list_only_flags) or hindi_verdict == "wrong"

            if has_severe_non_list_flag or (
                not removed_terms and not questionable_terms and (critical_flags or score < 0.65 or (not pass_rec and score < 0.70))
            ) or ((removed_terms or questionable_terms) and score < 0.45 and has_severe_non_list_flag):
                transition_candidate(cand, LLMCandidate.State.VERIFIER_REJECTED)
                rejected_count += 1
            elif removed_terms or questionable_terms:
                transition_candidate(cand, LLMCandidate.State.NEEDS_HUMAN_REVIEW)
                needs_review_count += 1
            elif (
                auto_flag
                and cand.action_type == LLMCandidate.ActionType.PATCH_ITEM
                and not cand.deterministic_errors
                and not cand.deterministic_warnings
                and not prior_similar
                and hindi_verdict not in {"wrong", "questionable"}
                and pass_rec
                and score >= 0.85
                and cand.target_item_id
            ):
                transition_candidate(
                    cand,
                    LLMCandidate.State.APPROVED,
                    allow_auto_approve=True,
                    notes="Auto-approved missing-field enrichment (LLM_AUTO_APPROVE_ENRICHMENT=True).",
                )
                auto_approved_count += 1
            else:
                transition_candidate(cand, LLMCandidate.State.NEEDS_HUMAN_REVIEW)
                needs_review_count += 1

            verified_count += 1
            job = cand.job
            job.verifier_provider = resp.provider
            job.verifier_model = resp.model
            job.prompt_version = prompt_version
            job.total_requests += 1
            job.total_input_tokens += int(resp.input_tokens or 0)
            job.total_output_tokens += int(resp.output_tokens or 0)
            job.save(
                update_fields=[
                    "verifier_provider",
                    "verifier_model",
                    "prompt_version",
                    "total_requests",
                    "total_input_tokens",
                    "total_output_tokens",
                    "updated_at",
                ]
            )
            touched_jobs.add(job.id)
            batch_scores_by_job.setdefault(job.id, []).append(round(score, 4))

    for jid in touched_jobs:
        j = LLMGenerationJob.objects.get(id=jid)
        scores = batch_scores_by_job.get(jid, [])
        if len(scores) >= 2 and all(s == 1.0 for s in scores):
            j.rubber_stamp_flagged = True
            j.rubber_stamp_note = (
                f"Verifier may be rubber-stamping: all {len(scores)} candidates "
                f"in batch received identical score 1.0."
            )
            rubber_stamp_jobs.append(jid)
        if stopped_for_budget:
            j.status = LLMGenerationJob.Status.BUDGET_STOPPED
            j.error_summary = error_message[:1000]
        j.save(update_fields=["status", "error_summary", "rubber_stamp_flagged", "rubber_stamp_note", "updated_at"])
        j.refresh_state_counts()

    return {
        "dry_run": False,
        "prompt_version": prompt_version,
        "verified": verified_count,
        "needs_human_review": needs_review_count,
        "auto_approved": auto_approved_count,
        "verifier_rejected": rejected_count,
        "rubber_stamp_flagged_jobs": rubber_stamp_jobs,
        "budget_stopped": stopped_for_budget,
        "error_summary": error_message,
    }


def _build_vocab_row_from_candidate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    headword = str(payload["headword"]).strip()
    item_type = str(payload["item_type"]).strip().lower()
    meaning = str(payload["meaning"]).strip()
    hindi_gloss = str(payload.get("hindi_gloss") or "").strip()
    synonyms = [str(s).strip() for s in (payload.get("synonyms") or []) if str(s).strip()]
    antonyms = [str(a).strip() for a in (payload.get("antonyms") or []) if str(a).strip()]
    examples = [str(e).strip() for e in (payload.get("example_sentences") or []) if str(e).strip()]
    example_sentence = str(payload.get("example_sentence") or (examples[0] if examples else "")).strip()
    if example_sentence and not examples:
        examples = [example_sentence]

    return {
        "slug": make_vocab_slug(headword, item_type),
        "item_type": item_type,
        "headword": headword,
        "phonetic": str(payload.get("phonetic") or "").strip(),
        "part_of_speech": str(payload.get("part_of_speech") or "").strip(),
        "meaning": meaning,
        "simple_explanation": str(payload.get("simple_explanation") or "").strip(),
        "hindi_gloss": hindi_gloss,
        "synonyms": synonyms,
        "antonyms": antonyms,
        "example_sentence": example_sentence,
        "example_sentences": examples,
        "mnemonic": str(payload.get("mnemonic") or "").strip(),
        "usage_note": str(payload.get("usage_note") or "").strip(),
        "emoji": str(payload.get("emoji") or "").strip(),
        "difficulty": int(payload["difficulty"]),
        "frequency_score": 50,
        "search_text": build_search_text(
            headword=headword,
            meaning=meaning,
            hindi_gloss=hindi_gloss,
            synonyms=synonyms,
            antonyms=antonyms,
        ),
        "content_source": VocabItem.ContentSource.LLM_PROMOTED,
        "owner_verified": False,
        "ai_exam_relevance": str(
            payload.get("ai_exam_relevance") or VocabItem.AiExamRelevance.UNASSESSED
        ).strip().lower(),
        "ai_relevance_note": str(payload.get("ai_relevance_note") or "").strip()[:240],
        "pyq_tags": [],
    }


def _apply_patch_to_vocab_item(item: VocabItem, patch: dict[str, Any]) -> list[str]:
    changed_fields: list[str] = []
    allowed_fields = (
        "part_of_speech",
        "phonetic",
        "simple_explanation",
        "hindi_gloss",
        "mnemonic",
        "usage_note",
        "emoji",
        "ai_exam_relevance",
        "ai_relevance_note",
    )
    for field_name in allowed_fields:
        if field_name not in patch:
            continue
        new_val = str(patch[field_name]).strip()
        if field_name == "ai_relevance_note":
            new_val = new_val[:240]
        if getattr(item, field_name) != new_val:
            setattr(item, field_name, new_val)
            changed_fields.append(field_name)

    if "example_sentences" in patch:
        examples = [str(e).strip() for e in patch["example_sentences"] if str(e).strip()]
        if examples and not item.example_sentences:
            item.example_sentences = examples
            changed_fields.append("example_sentences")
            if not item.example_sentence:
                item.example_sentence = examples[0]
                changed_fields.append("example_sentence")

    if changed_fields:
        item.search_text = build_search_text(
            headword=item.headword,
            meaning=item.meaning,
            hindi_gloss=item.hindi_gloss,
            synonyms=item.synonyms or (),
            antonyms=item.antonyms or (),
        )
        changed_fields.append("search_text")
        item.save(update_fields=list(dict.fromkeys([*changed_fields, "updated_at"])))
    return changed_fields


def promote_candidates(
    *,
    candidate_ids: list[int] | None = None,
    job_id: int | None = None,
    reviewer=None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Promote APPROVED candidates atomically to VocabItem and write LLMPromotionAuditLog."""
    qs = LLMCandidate.objects.filter(state=LLMCandidate.State.APPROVED).order_by("id")
    if candidate_ids is not None:
        qs = qs.filter(id__in=candidate_ids)
    if job_id is not None:
        qs = qs.filter(job_id=job_id)

    targets = list(qs)
    if dry_run:
        return {
            "dry_run": True,
            "approved_ready_count": len(targets),
            "candidate_ids": [c.id for c in targets],
        }

    promoted_count = 0
    failed: list[dict[str, Any]] = []
    touched_jobs: set[int] = set()

    for cand_ref in targets:
        try:
            with transaction.atomic():
                cand = LLMCandidate.objects.select_for_update().get(id=cand_ref.id)
                if cand.state != LLMCandidate.State.APPROVED:
                    continue

                recheck = validate_candidate_against_db(
                    action_type=cand.action_type,
                    payload=cand.payload,
                    target_item=cand.target_item,
                    batch_headwords=[],
                )
                if not recheck.is_valid:
                    cand.deterministic_errors = recheck.errors
                    cand.save(update_fields=["deterministic_errors", "updated_at"])
                    raise ValueError(
                        f"Promotion blocked by deterministic re-check: {recheck.errors}"
                    )

                if cand.action_type == LLMCandidate.ActionType.CREATE_ITEM:
                    row = _build_vocab_row_from_candidate_payload(cand.payload)
                    vocab_item, outcome = upsert_validated_row(row, sync_pyq_tags=False)
                    changed = list(row.keys())
                elif cand.action_type == LLMCandidate.ActionType.PATCH_ITEM:
                    if cand.target_item is None:
                        raise ValueError("PATCH_ITEM candidate has no target_item.")
                    vocab_item = VocabItem.objects.select_for_update().get(id=cand.target_item_id)
                    changed = _apply_patch_to_vocab_item(vocab_item, cand.payload)
                    outcome = "patched"
                else:
                    raise ValueError(f"Unsupported action_type {cand.action_type!r}.")

                cand.promoted_item = vocab_item
                cand.save(update_fields=["promoted_item", "updated_at"])
                transition_candidate(cand, LLMCandidate.State.PROMOTED)

                LLMPromotionAuditLog.objects.create(
                    candidate=cand,
                    promoted_item=vocab_item,
                    action_type=cand.action_type,
                    reviewer=reviewer or cand.reviewed_by,
                    summary={
                        "outcome": outcome,
                        "changed_fields": changed,
                        "verifier_score": cand.verifier_score,
                        "generator_model": cand.generator_model,
                        "verifier_model": cand.verifier_model,
                    },
                )
                promoted_count += 1
                touched_jobs.add(cand.job_id)
        except Exception as exc:
            failed.append({"candidate_id": cand_ref.id, "headword": cand_ref.headword, "error": str(exc)})

    for jid in touched_jobs:
        LLMGenerationJob.objects.get(id=jid).refresh_state_counts()

    return {
        "dry_run": False,
        "promoted": promoted_count,
        "failed": failed,
    }


def compute_pipeline_report() -> dict[str, Any]:
    """Compute inventory coverage, candidate funnel counts, job status, and today's usage caps."""
    plan = load_topic_plan()
    tracks = plan.get("tracks") or {}

    by_source_rows = VocabItem.objects.values("content_source").annotate(cnt=Count("id"))
    vocab_by_source = {r["content_source"]: int(r["cnt"]) for r in by_source_rows}

    by_type_source_rows = VocabItem.objects.values("item_type", "content_source").annotate(cnt=Count("id"))
    by_type_source: dict[str, dict[str, int]] = {}
    for row in by_type_source_rows:
        by_type_source.setdefault(row["item_type"], {})[row["content_source"]] = int(row["cnt"])

    track_progress: dict[str, dict[str, Any]] = {}
    for track_name, cfg in tracks.items():
        if not cfg.get("enabled"):
            track_progress[track_name] = {
                "enabled": False,
                "target_new_items": int(cfg.get("target_new_items", 0)),
                "promoted": 0,
                "staged_open": 0,
            }
            continue
        item_type = cfg["item_type"]
        diffs = cfg.get("difficulties") or [1, 2, 3, 4, 5]
        promoted_cnt = VocabItem.objects.filter(
            item_type=item_type,
            difficulty__in=diffs,
            content_source=VocabItem.ContentSource.LLM_PROMOTED,
        ).count()
        staged_open_cnt = LLMCandidate.objects.filter(
            item_type=item_type,
            job__target_track=track_name,
            state__in=[
                LLMCandidate.State.DET_PASSED,
                LLMCandidate.State.VERIFYING,
                LLMCandidate.State.NEEDS_HUMAN_REVIEW,
                LLMCandidate.State.APPROVED,
            ],
        ).count()
        track_progress[track_name] = {
            "enabled": True,
            "item_type": item_type,
            "difficulties": diffs,
            "target_new_items": int(cfg.get("target_new_items", 0)),
            "promoted": promoted_cnt,
            "staged_open": staged_open_cnt,
        }

    cand_rows = LLMCandidate.objects.values("state").annotate(cnt=Count("id"))
    candidates_by_state = {r["state"]: int(r["cnt"]) for r in cand_rows}

    job_rows = LLMGenerationJob.objects.values("status").annotate(cnt=Count("id"))
    jobs_by_status = {r["status"]: int(r["cnt"]) for r in job_rows}

    today = timezone.localdate()
    today_logs = LLMProviderUsageLog.objects.filter(created_at__date=today)
    used_requests = today_logs.count()
    agg = today_logs.aggregate(in_sum=Sum("input_tokens"), out_sum=Sum("output_tokens"))
    used_tokens = int(agg.get("in_sum") or 0) + int(agg.get("out_sum") or 0)

    unverified_promoted = VocabItem.objects.filter(
        content_source=VocabItem.ContentSource.LLM_PROMOTED,
        owner_verified=False,
    ).count()
    rubber_flagged = [
        {"id": j.id, "target_track": j.target_track, "note": j.rubber_stamp_note}
        for j in LLMGenerationJob.objects.filter(rubber_stamp_flagged=True).order_by("-id")[:10]
    ]

    latest_calibration = None
    audit_dir = _audit_data_dir()
    if audit_dir.is_dir():
        cal_files = sorted(audit_dir.glob("calibration_run_*.json"), reverse=True)
        for cf in cal_files:
            try:
                cdata = json.loads(cf.read_text(encoding="utf-8"))
                if "summary" in cdata:
                    s = cdata["summary"]
                    latest_calibration = {
                        "file": cf.name,
                        "timestamp_utc": cdata.get("updated_at_utc") or cdata.get("started_at_utc"),
                        "overall_pass": s.get("overall_pass"),
                        "instability_rate": s.get("instability_rate"),
                        "original_24": s.get("original_24"),
                        "full_36": s.get("full_36"),
                    }
                    break
            except Exception:
                continue

    return {
        "vocab_total": sum(vocab_by_source.values()),
        "vocab_by_content_source": vocab_by_source,
        "vocab_by_type_and_source": by_type_source,
        "track_progress": track_progress,
        "candidates_by_state": candidates_by_state,
        "jobs_by_status": jobs_by_status,
        "unverified_llm_promoted": unverified_promoted,
        "rubber_stamp_flagged_jobs": rubber_flagged,
        "latest_calibration": latest_calibration,
        "daily_usage": {
            "date": str(today),
            "requests": used_requests,
            "request_cap": int(getattr(settings, "LLM_DAILY_REQUEST_CAP", 200)),
            "tokens": used_tokens,
            "token_cap": int(getattr(settings, "LLM_DAILY_TOKEN_CAP", 500000)),
        },
    }


def is_negative_caught(
    case: dict[str, Any],
    det_res: ValidationResult,
    report: dict[str, Any],
) -> tuple[bool, str]:
    """Check whether a negative control was genuinely caught (flag or specific bad term, never low score alone)."""
    if not det_res.is_valid:
        return True, "deterministic_validator"

    expected_flags = {
        str(f).strip().lower()
        for f in (case.get("expected_critical_flags") or [])
        if str(f).strip()
    }
    report_flags = {
        str(f).strip().lower()
        for f in (report.get("critical_flags") or [])
        if str(f).strip()
    }
    if expected_flags & report_flags:
        return True, f"critical_flag:{sorted(expected_flags & report_flags)[0]}"

    bad_field = str(case.get("expected_bad_field") or "").strip().lower()
    expected_terms = [
        str(t).strip().lower()
        for t in (case.get("expected_bad_terms") or [])
        if str(t).strip()
    ]

    if bad_field == "hindi_gloss":
        h_verdict = str(report.get("hindi_gloss_verdict") or "").strip().lower()
        if h_verdict in {"wrong", "questionable"}:
            return True, f"hindi_gloss_verdict:{h_verdict}"

    if bad_field == "meaning":
        if "inaccurate_meaning" in report_flags or "sense_mismatch" in report_flags:
            return True, "meaning_flag"
        meaning_acc = float(report.get("meaning_accuracy", 10.0))
        reasoning_low = str(report.get("reasoning") or "").lower()
        if meaning_acc <= 5.0 and not bool(report.get("pass_recommendation", True)) and any(
            kw in reasoning_low for kw in ("meaning", "definition", "opposite", "wrong", "inaccurate")
        ):
            return True, "meaning_verdict"

    term_verdicts = report.get("term_verdicts") or []
    if isinstance(term_verdicts, list):
        for tv in term_verdicts:
            if not isinstance(tv, dict):
                continue
            tv_field = str(tv.get("field") or "").strip().lower()
            tv_term = str(tv.get("term") or "").strip().lower()
            tv_verdict = str(tv.get("verdict") or "").strip().lower()
            if tv_verdict in {"wrong", "questionable"} and (
                (not bad_field or tv_field == bad_field)
                and (tv_term in expected_terms if expected_terms else False)
            ):
                return True, f"term_verdict:{tv_field}:{tv_term}"

    # Check if verifier explicitly quoted a specific bad term in reasoning/fixes alongside rejection
    text_blob = " ".join(
        [
            str(report.get("reasoning") or ""),
            *[str(s) for s in (report.get("suggested_fixes") or [])],
            str(report.get("hindi_gloss_reason") or ""),
        ]
    ).lower()
    if expected_terms and not bool(report.get("pass_recommendation", True)):
        for bad_term in expected_terms:
            if (
                f"'{bad_term}'" in text_blob
                or f'"{bad_term}"' in text_blob
                or (bad_term in text_blob and report_flags)
            ):
                return True, f"quoted_bad_term:{bad_term}"

    return False, "missed"


def is_positive_false_alarm(det_res: ValidationResult, report: dict[str, Any]) -> bool:
    """Return True if a positive control was erroneously rejected or critically flagged."""
    if not det_res.is_valid:
        return True
    critical_flags = [f for f in (report.get("critical_flags") or []) if str(f).strip()]
    hindi_verdict = str(report.get("hindi_gloss_verdict") or "").strip().lower()
    pass_rec = bool(report.get("pass_recommendation", True))
    raw_score = float(report.get("overall_score", 0.0))
    term_verdicts = report.get("term_verdicts") or []
    has_wrong_term = any(
        isinstance(tv, dict) and str(tv.get("verdict") or "").lower() == "wrong"
        for tv in term_verdicts
    )
    return bool(
        critical_flags
        or has_wrong_term
        or hindi_verdict == "wrong"
        or raw_score < 6.5
        or (not pass_rec and raw_score < 7.0)
    )


def _summarize_calibration_subset(records: list[dict[str, Any]], *, mode: str) -> dict[str, Any]:
    negs = [r for r in records if r["control_type"] == "negative"]
    pos = [r for r in records if r["control_type"] == "positive"]
    tp = sum(1 for r in negs if r["caught"])
    fn = len(negs) - tp
    fp = sum(1 for r in pos if r["false_alarm"])
    tn = len(pos) - fp
    catch_rate = (tp / len(negs)) if negs else None
    fa_rate = (fp / len(pos)) if pos else None

    if mode == "original_24":
        passed = True
        if negs:
            min_caught = 10 if len(negs) == 12 else math.ceil(0.80 * len(negs))
            passed = passed and (tp >= min_caught)
        if pos:
            max_fa = 2 if len(pos) == 12 else math.floor(0.20 * len(pos))
            passed = passed and (fp <= max_fa)
    else:
        passed = True
        if negs:
            passed = passed and (tp / len(negs) >= 0.80)
        if pos:
            passed = passed and (fp / len(pos) <= 0.15)

    return {
        "total": len(records),
        "negatives_caught": tp,
        "negatives_total": len(negs),
        "negatives_missed": fn,
        "catch_rate": round(catch_rate, 4) if catch_rate is not None else None,
        "positives_falsely_flagged": fp,
        "positives_total": len(pos),
        "false_alarm_rate": round(fa_rate, 4) if fa_rate is not None else None,
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
    }


def _compute_calibration_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    orig_records = [r for r in records if r.get("control_origin") == "original_24"]
    orig_summary = _summarize_calibration_subset(orig_records, mode="original_24") if orig_records else None
    full_summary = _summarize_calibration_subset(records, mode="full_36")

    neg_scores = [r["verifier_score"] for r in records if r["control_type"] == "negative"]
    pos_scores = [r["verifier_score"] for r in records if r["control_type"] == "positive"]
    mean_neg = round(sum(neg_scores) / len(neg_scores), 4) if neg_scores else None
    mean_pos = round(sum(pos_scores) / len(pos_scores), 4) if pos_scores else None

    flag_totals: dict[str, list[bool]] = {}
    for r in records:
        if r["control_type"] != "negative":
            continue
        for flag in r.get("expected_critical_flags") or []:
            flag_totals.setdefault(flag, []).append(bool(r["caught"]))
    per_flag_recall = {
        flag: round(sum(hits) / len(hits), 4)
        for flag, hits in sorted(flag_totals.items())
    }

    multi_runs = [r for r in records if r.get("runs_count", 1) >= 2]
    disagreements = sum(1 for r in multi_runs if r.get("disagreed"))
    instability_rate = round(disagreements / len(multi_runs), 4) if multi_runs else 0.0

    misses = [
        {
            "id": r["id"],
            "control_origin": r.get("control_origin"),
            "expected_critical_flags": r.get("expected_critical_flags"),
            "expected_bad_terms": r.get("expected_bad_terms"),
            "verifier_score": r.get("verifier_score"),
            "critical_flags": r.get("verifier_flags"),
            "hindi_gloss_verdict": r.get("hindi_gloss_verdict"),
            "term_verdicts": r.get("term_verdicts"),
            "reasoning": r.get("reasoning"),
        }
        for r in records
        if (r["control_type"] == "negative" and not r["caught"])
        or (r["control_type"] == "positive" and r["false_alarm"])
    ]

    overall_pass = full_summary["passed"] and (orig_summary["passed"] if orig_summary else True)
    return {
        "total_cases": len(records),
        "original_24": orig_summary,
        "full_36": full_summary,
        "overall_pass": overall_pass,
        "status": "PASS" if overall_pass else "FAIL",
        "mean_score_negatives": mean_neg,
        "mean_score_positives": mean_pos,
        "per_flag_recall": per_flag_recall,
        "disagreement_count": disagreements,
        "instability_cases": len(multi_runs),
        "instability_rate": instability_rate,
        "misses": misses,
    }


def _resolve_calibration_output_path(
    *, resume: str | Path | None, output_path: Path | None
) -> tuple[Path, dict[str, dict[str, Any]], str]:
    audit_dir = _audit_data_dir()
    if output_path is not None:
        target_path = Path(output_path)
    elif resume is not None:
        if str(resume).lower() == "latest":
            audit_dir.mkdir(parents=True, exist_ok=True)
            files = sorted(audit_dir.glob("calibration_run_*.json"), reverse=True)
            if not files:
                raise FileNotFoundError(f"No prior calibration_run_*.json files found in {audit_dir}.")
            target_path = files[0]
        else:
            target_path = Path(resume)
            if not target_path.exists():
                raise FileNotFoundError(f"Calibration resume file not found: {target_path}")
    else:
        audit_dir.mkdir(parents=True, exist_ok=True)
        ts = timezone.now().strftime("%Y%m%d_%H%M%S")
        target_path = audit_dir / f"calibration_run_{ts}.json"

    existing_by_id: dict[str, dict[str, Any]] = {}
    started_at = timezone.now().isoformat()
    if resume is not None and target_path.exists():
        loaded = json.loads(target_path.read_text(encoding="utf-8"))
        started_at = str(loaded.get("started_at_utc") or started_at)
        for rec in loaded.get("results") or []:
            if isinstance(rec, dict) and rec.get("id"):
                existing_by_id[str(rec["id"])] = rec

    return target_path, existing_by_id, started_at


def run_calibration(
    *,
    only: str | None = None,
    offset: int = 0,
    limit: int | None = None,
    resume: str | Path | None = None,
    pace_seconds: float = 20.0,
    seed: int | None = None,
    temperature: float = 0.1,
    repeats: int = 2,
    prompt_version: str = "v2",
    dry_run: bool = False,
    generator_family: str = "gpt-oss",
    output_path: Path | None = None,
    gateway_complete: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Evaluate deterministic + LLM verifier accuracy & stability against golden_set.json."""
    if only not in (None, "negatives", "positives"):
        raise ValueError("--only must be 'negatives' or 'positives'.")
    if offset < 0:
        raise ValueError("--offset must be >= 0.")
    if repeats < 1:
        raise ValueError("repeats must be >= 1.")

    all_cases = load_golden_set()
    filtered_cases = all_cases
    if only == "negatives":
        filtered_cases = [c for c in all_cases if c.get("control_type") == "negative"]
    elif only == "positives":
        filtered_cases = [c for c in all_cases if c.get("control_type") == "positive"]

    sliced = filtered_cases[offset:]
    if limit is not None:
        sliced = sliced[:limit]

    if dry_run:
        neg_cnt = sum(1 for c in sliced if c.get("control_type") == "negative")
        pos_cnt = sum(1 for c in sliced if c.get("control_type") == "positive")
        return {
            "dry_run": True,
            "prompt_version": prompt_version,
            "only": only,
            "offset": offset,
            "total_cases": len(sliced),
            "negative_controls": neg_cnt,
            "positive_controls": pos_cnt,
            "pace_seconds": pace_seconds,
            "repeats": repeats,
            "seed": seed,
            "temperature": temperature,
            "sample_ids": [c["id"] for c in sliced[:6]],
        }

    complete_fn = gateway_complete or complete
    if gateway_complete is None:
        _require_effective_kill_switch()

    target_path, existing_by_id, started_at = _resolve_calibration_output_path(
        resume=resume,
        output_path=output_path,
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    known_pos = load_known_pos_index()
    call_counter = 0

    for case in sliced:
        cid = str(case["id"])
        if cid in existing_by_id:
            continue

        payload = case["payload"]
        is_negative = case["control_type"] == "negative"
        det_res = validate_candidate_payload(
            action_type="create_item",
            payload=payload,
            existing_items=(),
            batch_headwords=(),
            known_pos_by_word=known_pos,
        )

        run_outcomes: list[dict[str, Any]] = []
        for rep_idx in range(repeats):
            if call_counter > 0 and pace_seconds > 0:
                sleep_fn(pace_seconds)
            report, score, _resp = _evaluate_candidate_with_verifier(
                payload=payload,
                action_type="create_item",
                item_type=payload["item_type"],
                generator_family=generator_family,
                job_ref="calibration",
                complete_fn=complete_fn,
                prompt_version=prompt_version,
                seed=seed,
                temperature=temperature,
            )
            call_counter += 1
            if is_negative:
                caught_r, reason_r = is_negative_caught(case, det_res, report)
                pred_reject = caught_r
                fa_r = False
            else:
                fa_r = is_positive_false_alarm(det_res, report)
                caught_r, reason_r = False, ("false_alarm" if fa_r else "clean_pass")
                pred_reject = fa_r

            run_outcomes.append(
                {
                    "run": rep_idx + 1,
                    "seed": seed,
                    "score": round(score, 4),
                    "critical_flags": list(report.get("critical_flags") or []),
                    "term_verdicts": list(report.get("term_verdicts") or []),
                    "hindi_gloss_verdict": report.get("hindi_gloss_verdict"),
                    "linguistic_source": report.get("linguistic_source", ""),
                    "pass_recommendation": bool(report.get("pass_recommendation")),
                    "reasoning": report.get("reasoning", ""),
                    "caught": caught_r,
                    "false_alarm": fa_r,
                    "predicted_reject": pred_reject,
                    "reason": reason_r,
                }
            )

        primary = run_outcomes[0]
        disagreed = (
            len({ro["predicted_reject"] for ro in run_outcomes}) > 1
            if len(run_outcomes) >= 2
            else False
        )
        record = {
            "id": cid,
            "control_type": case["control_type"],
            "control_origin": case.get("control_origin", "original_24"),
            "author": case.get("author", ""),
            "expected_critical_flags": list(case.get("expected_critical_flags") or []),
            "expected_bad_field": case.get("expected_bad_field", ""),
            "expected_bad_terms": list(case.get("expected_bad_terms") or []),
            "det_valid": det_res.is_valid,
            "det_errors": det_res.errors,
            "verifier_score": primary["score"],
            "verifier_flags": primary["critical_flags"],
            "term_verdicts": primary["term_verdicts"],
            "hindi_gloss_verdict": primary["hindi_gloss_verdict"],
            "linguistic_source": primary["linguistic_source"],
            "pass_recommendation": primary["pass_recommendation"],
            "reasoning": primary["reasoning"],
            "caught": primary["caught"],
            "false_alarm": primary["false_alarm"],
            "catch_reason": primary["reason"],
            "predicted_reject": primary["predicted_reject"],
            "runs_count": len(run_outcomes),
            "disagreed": disagreed,
            "runs": run_outcomes,
        }
        existing_by_id[cid] = record

        ordered_records = [
            existing_by_id[str(c["id"])]
            for c in sliced
            if str(c["id"]) in existing_by_id
        ] + [
            r for k, r in existing_by_id.items() if k not in {str(c["id"]) for c in sliced}
        ]
        summary_now = _compute_calibration_summary(ordered_records)
        target_path.write_text(
            json.dumps(
                {
                    "started_at_utc": started_at,
                    "updated_at_utc": timezone.now().isoformat(),
                    "prompt_version": prompt_version,
                    "seed": seed,
                    "temperature": temperature,
                    "repeats": repeats,
                    "summary": summary_now,
                    "results": ordered_records,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    ordered_final = [
        existing_by_id[str(c["id"])]
        for c in sliced
        if str(c["id"]) in existing_by_id
    ]
    summary = _compute_calibration_summary(ordered_final)
    orig = summary["original_24"] or {}
    full = summary["full_36"]

    return {
        "dry_run": False,
        "prompt_version": prompt_version,
        "output_file": str(target_path),
        "total_cases": summary["total_cases"],
        "status": summary["status"],
        "overall_pass": summary["overall_pass"],
        "original_24": summary["original_24"],
        "full_36": full,
        "mean_score_negatives": summary["mean_score_negatives"],
        "mean_score_positives": summary["mean_score_positives"],
        "per_flag_recall": summary["per_flag_recall"],
        "disagreement_count": summary["disagreement_count"],
        "instability_cases": summary["instability_cases"],
        "instability_rate": summary["instability_rate"],
        "misses": summary["misses"],
        # Backward-compatible aggregate aliases for callers
        "true_positives": full["negatives_caught"],
        "false_negatives": full["negatives_missed"],
        "true_negatives": full["positives_total"] - full["positives_falsely_flagged"],
        "false_positives": full["positives_falsely_flagged"],
        "negative_catch_rate": full["catch_rate"] or 0.0,
        "positive_false_rejection_rate": full["false_alarm_rate"] or 0.0,
        "details": ordered_final,
    }
