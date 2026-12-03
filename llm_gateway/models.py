"""Models for runtime LLM kill switch and full provider attempt usage logging."""
from __future__ import annotations

from django.db import models


class LLMSettings(models.Model):
    """Singleton runtime kill switch editable from Django Admin."""

    enabled = models.BooleanField(
        default=False,
        help_text="Runtime kill switch. Effective enabled requires BOTH settings.LLM_ENABLED and this flag.",
    )
    notes = models.CharField(max_length=255, blank=True, default="")
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "LLM Settings"
        verbose_name_plural = "LLM Settings"

    def save(self, *args, **kwargs) -> None:
        self.pk = 1
        super().save(*args, **kwargs)

    @classmethod
    def get_solo(cls) -> "LLMSettings":
        obj, _ = cls.objects.get_or_create(pk=1, defaults={"enabled": False})
        return obj

    def __str__(self) -> str:
        return f"LLMSettings(enabled={self.enabled})"


class LLMProviderUsageLog(models.Model):
    """Audit log recording every LLM provider request attempt (success or failure)."""

    provider = models.CharField(max_length=32, db_index=True)
    model = models.CharField(max_length=128, db_index=True)
    role = models.CharField(max_length=32, db_index=True)
    prompt_version = models.CharField(max_length=64, db_index=True)
    job_ref = models.CharField(max_length=128, null=True, blank=True, db_index=True)
    success = models.BooleanField(default=False, db_index=True)
    http_status = models.PositiveSmallIntegerField(null=True, blank=True)
    error_type = models.CharField(max_length=64, blank=True, default="")
    latency_ms = models.PositiveIntegerField(default=0)
    input_tokens = models.PositiveIntegerField(default=0)
    output_tokens = models.PositiveIntegerField(default=0)
    retry_count = models.PositiveSmallIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at", "-id"]
        indexes = [
            models.Index(fields=["created_at", "provider"], name="idx_llm_usage_day_provider"),
        ]

    def __str__(self) -> str:
        status_tag = "OK" if self.success else (self.error_type or "ERR")
        return f"{self.provider}:{self.model} [{self.role}] {status_tag} ({self.http_status})"
