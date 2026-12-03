"""Staging pipeline models: jobs, candidates, and promotion audit logs."""
from __future__ import annotations

from django.conf import settings
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.db.models import Count

from vocab.models import VocabItem


class LLMGenerationJob(models.Model):
    """Batch generation, enrichment, or verification job metadata."""

    class JobType(models.TextChoices):
        GENERATE_NEW = "generate_new", "Generate New Items"
        ENRICH_EXISTING = "enrich_existing", "Enrich Existing Items"
        VERIFY_EXISTING = "verify_existing", "Verify Existing Candidates"

    class Status(models.TextChoices):
        QUEUED = "queued", "Queued"
        RUNNING = "running", "Running"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"
        CANCELLED = "cancelled", "Cancelled"
        BUDGET_STOPPED = "budget_stopped", "Budget Stopped"

    job_type = models.CharField(max_length=24, choices=JobType.choices, db_index=True)
    target_track = models.CharField(max_length=32, db_index=True)
    target_difficulty = models.PositiveSmallIntegerField(
        null=True,
        blank=True,
        validators=[MinValueValidator(1), MaxValueValidator(5)],
    )
    theme = models.CharField(max_length=120, blank=True, default="")
    requested_count = models.PositiveIntegerField(default=0)
    status = models.CharField(
        max_length=24,
        choices=Status.choices,
        default=Status.QUEUED,
        db_index=True,
    )
    prompt_version = models.CharField(max_length=64, default="v1")
    generator_provider = models.CharField(max_length=32, blank=True, default="")
    generator_model = models.CharField(max_length=128, blank=True, default="")
    verifier_provider = models.CharField(max_length=32, blank=True, default="")
    verifier_model = models.CharField(max_length=128, blank=True, default="")
    counts_by_state = models.JSONField(default=dict, blank=True)
    total_requests = models.PositiveIntegerField(default=0)
    total_input_tokens = models.PositiveIntegerField(default=0)
    total_output_tokens = models.PositiveIntegerField(default=0)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="llm_generation_jobs",
    )
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    updated_at = models.DateTimeField(auto_now=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    rubber_stamp_flagged = models.BooleanField(default=False, db_index=True)
    rubber_stamp_note = models.CharField(max_length=240, blank=True, default="")
    error_summary = models.TextField(blank=True, default="")

    class Meta:
        ordering = ["-created_at", "-id"]
        indexes = [
            models.Index(
                fields=["job_type", "target_track", "target_difficulty", "status"],
                name="idx_llm_job_concurrency",
            ),
        ]

    def refresh_state_counts(self, save: bool = True) -> dict[str, int]:
        rows = self.candidates.values("state").annotate(cnt=Count("id"))
        counts = {r["state"]: int(r["cnt"]) for r in rows}
        self.counts_by_state = counts
        if save:
            self.save(update_fields=["counts_by_state", "updated_at"])
        return counts

    def __str__(self) -> str:
        diff = f" d{self.target_difficulty}" if self.target_difficulty else ""
        return f"Job #{self.id} {self.job_type} ({self.target_track}{diff}) [{self.status}]"


class LLMCandidate(models.Model):
    """Staged vocabulary item creation or enrichment patch awaiting review/promotion."""

    class ActionType(models.TextChoices):
        CREATE_ITEM = "create_item", "Create New Item"
        PATCH_ITEM = "patch_item", "Enrich Existing Item"

    class State(models.TextChoices):
        DRAFTED = "DRAFTED", "Drafted"
        DET_REJECTED = "DET_REJECTED", "Deterministic Rejected"
        DET_PASSED = "DET_PASSED", "Deterministic Passed"
        VERIFYING = "VERIFYING", "Verifying"
        VERIFIER_REJECTED = "VERIFIER_REJECTED", "Verifier Rejected"
        NEEDS_HUMAN_REVIEW = "NEEDS_HUMAN_REVIEW", "Needs Human Review"
        APPROVED = "APPROVED", "Approved"
        HUMAN_REJECTED = "HUMAN_REJECTED", "Human Rejected"
        PROMOTED = "PROMOTED", "Promoted"

    job = models.ForeignKey(
        LLMGenerationJob,
        on_delete=models.CASCADE,
        related_name="candidates",
    )
    action_type = models.CharField(max_length=20, choices=ActionType.choices, db_index=True)
    target_item = models.ForeignKey(
        VocabItem,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="llm_candidates",
    )
    item_type = models.CharField(max_length=20, db_index=True)
    headword = models.CharField(max_length=255)
    normalized_headword = models.CharField(max_length=255, db_index=True)
    payload = models.JSONField(default=dict)
    state = models.CharField(
        max_length=24,
        choices=State.choices,
        default=State.DRAFTED,
        db_index=True,
    )
    deterministic_errors = models.JSONField(default=list, blank=True)
    deterministic_warnings = models.JSONField(default=list, blank=True)
    generator_provider = models.CharField(max_length=32, blank=True, default="")
    generator_model = models.CharField(max_length=128, blank=True, default="")
    generator_family = models.CharField(max_length=64, blank=True, default="")
    verifier_provider = models.CharField(max_length=32, blank=True, default="")
    verifier_model = models.CharField(max_length=128, blank=True, default="")
    prompt_version = models.CharField(max_length=32, default="v2")
    verifier_score = models.FloatField(
        null=True,
        blank=True,
        validators=[MinValueValidator(0.0), MaxValueValidator(1.0)],
    )
    verifier_report = models.JSONField(default=dict, blank=True)
    hindi_gloss_checked = models.BooleanField(default=False)
    reviewed_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="reviewed_llm_candidates",
    )
    reviewed_at = models.DateTimeField(null=True, blank=True)
    review_notes = models.TextField(blank=True, default="")
    promoted_item = models.ForeignKey(
        VocabItem,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="promoted_from_candidates",
    )
    promoted_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["state", "-verifier_score", "-id"]
        indexes = [
            models.Index(fields=["item_type", "normalized_headword"], name="idx_cand_type_norm_hw"),
            models.Index(fields=["state", "-verifier_score"], name="idx_cand_state_score"),
        ]

    def __str__(self) -> str:
        return f"{self.headword} ({self.item_type}, {self.action_type}) [{self.state}]"


class LLMPromotionAuditLog(models.Model):
    """Immutable audit trail written atomically whenever a candidate is promoted to VocabItem."""

    candidate = models.ForeignKey(
        LLMCandidate,
        on_delete=models.CASCADE,
        related_name="promotion_audit_logs",
    )
    promoted_item = models.ForeignKey(
        VocabItem,
        on_delete=models.CASCADE,
        related_name="promotion_audit_logs",
    )
    action_type = models.CharField(max_length=20)
    reviewer = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="llm_promotion_audits",
    )
    summary = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at", "-id"]

    def __str__(self) -> str:
        return f"Promoted cand#{self.candidate_id} -> vocab#{self.promoted_item_id}"
