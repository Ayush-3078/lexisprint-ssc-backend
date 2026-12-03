"""Single-source-of-truth state transition rules for LLMCandidate."""
from __future__ import annotations

from django.conf import settings
from django.utils import timezone

from llm_pipeline.models import LLMCandidate

S = LLMCandidate.State

LEGAL_TRANSITIONS: dict[str, set[str]] = {
    S.DRAFTED: {S.DET_PASSED, S.DET_REJECTED},
    S.DET_PASSED: {S.VERIFYING},
    S.VERIFYING: {S.VERIFIER_REJECTED, S.NEEDS_HUMAN_REVIEW, S.APPROVED},
    S.VERIFIER_REJECTED: {S.NEEDS_HUMAN_REVIEW, S.VERIFYING},
    S.NEEDS_HUMAN_REVIEW: {S.APPROVED, S.HUMAN_REJECTED, S.VERIFYING},
    S.APPROVED: {S.PROMOTED, S.HUMAN_REJECTED, S.VERIFYING},
    S.DET_REJECTED: set(),
    S.HUMAN_REJECTED: set(),
    S.PROMOTED: set(),
}


class IllegalStateTransition(ValueError):
    """Raised when an operation attempts an illegal LLMCandidate state transition."""


def transition_candidate(
    candidate: LLMCandidate,
    target_state: str,
    *,
    actor=None,
    notes: str = "",
    allow_auto_approve: bool = False,
    save: bool = True,
) -> LLMCandidate:
    """Validate and apply a legal LLMCandidate state transition in one place."""
    current = candidate.state
    if target_state not in LEGAL_TRANSITIONS:
        raise IllegalStateTransition(f"Unknown target state: {target_state!r}")

    allowed = LEGAL_TRANSITIONS.get(current, set())
    if target_state not in allowed:
        raise IllegalStateTransition(
            f"Illegal candidate transition {current} -> {target_state} (id={candidate.pk})."
        )

    if target_state == S.APPROVED:
        if candidate.deterministic_errors:
            raise IllegalStateTransition(
                f"Cannot approve candidate id={candidate.pk} while deterministic_errors exist."
            )
        if current == S.VERIFYING:
            # Auto-approval from VERIFYING is permitted ONLY when explicitly enabled and patch_item
            auto_flag = bool(getattr(settings, "LLM_AUTO_APPROVE_ENRICHMENT", False))
            if not (
                allow_auto_approve
                and auto_flag
                and candidate.action_type == LLMCandidate.ActionType.PATCH_ITEM
                and not candidate.deterministic_warnings
            ):
                raise IllegalStateTransition(
                    "Direct VERIFYING -> APPROVED transition is disabled unless "
                    "LLM_AUTO_APPROVE_ENRICHMENT=True for clean patch_item candidates."
                )

    candidate.state = target_state
    update_fields = ["state", "updated_at"]

    if target_state in {S.APPROVED, S.HUMAN_REJECTED}:
        if actor is not None:
            candidate.reviewed_by = actor
            update_fields.append("reviewed_by")
        candidate.reviewed_at = timezone.now()
        update_fields.append("reviewed_at")
        if notes:
            candidate.review_notes = notes
            update_fields.append("review_notes")

    if target_state == S.VERIFYING:
        # Clear stale verifier fields when re-sending for verification
        if current in {S.NEEDS_HUMAN_REVIEW, S.APPROVED, S.VERIFIER_REJECTED}:
            candidate.verifier_score = None
            candidate.verifier_report = {}
            update_fields.extend(["verifier_score", "verifier_report"])

    if target_state == S.PROMOTED:
        candidate.promoted_at = timezone.now()
        update_fields.append("promoted_at")

    if save:
        candidate.save(update_fields=list(dict.fromkeys(update_fields)))
    return candidate
