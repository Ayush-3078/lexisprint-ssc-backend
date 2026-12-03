"""Django Admin registration for LLMSettings and read-only LLMProviderUsageLog."""
from __future__ import annotations

from django.contrib import admin, messages
from django.db.models import Avg, Count, Q, Sum
from django.db.models.functions import TruncDate

from llm_gateway.models import LLMProviderUsageLog, LLMSettings


@admin.register(LLMSettings)
class LLMSettingsAdmin(admin.ModelAdmin):
    list_display = ("id", "enabled", "notes", "updated_at")
    readonly_fields = ("updated_at",)

    def has_add_permission(self, request) -> bool:
        return not LLMSettings.objects.exists()

    def has_delete_permission(self, request, obj=None) -> bool:
        return False


@admin.register(LLMProviderUsageLog)
class LLMProviderUsageLogAdmin(admin.ModelAdmin):
    list_display = (
        "created_at",
        "provider",
        "model",
        "role",
        "prompt_version",
        "job_ref",
        "success",
        "http_status",
        "error_type",
        "input_tokens",
        "output_tokens",
        "latency_ms",
        "retry_count",
    )
    list_filter = ("provider", "role", "success", "error_type", "created_at")
    search_fields = ("model", "prompt_version", "job_ref", "error_type")
    readonly_fields = [f.name for f in LLMProviderUsageLog._meta.fields]
    actions = ["summarize_daily_usage"]

    def has_add_permission(self, request) -> bool:
        return False

    def has_change_permission(self, request, obj=None) -> bool:
        return False

    def has_delete_permission(self, request, obj=None) -> bool:
        return False

    @admin.action(description="Summarize daily usage by day and provider")
    def summarize_daily_usage(self, request, queryset) -> None:
        rows = (
            queryset.annotate(day=TruncDate("created_at"))
            .values("day", "provider")
            .annotate(
                total=Count("id"),
                ok=Count("id", filter=Q(success=True)),
                err=Count("id", filter=Q(success=False)),
                in_tok=Sum("input_tokens"),
                out_tok=Sum("output_tokens"),
                avg_ms=Avg("latency_ms"),
            )
            .order_by("-day", "provider")
        )
        if not rows:
            self.message_user(request, "No usage log rows selected.", level=messages.INFO)
            return
        summary_parts = [
            (
                f"{r['day']} {r['provider']}: {r['total']} calls "
                f"({r['ok']} ok / {r['err']} err), "
                f"tokens={int(r['in_tok'] or 0)}in/{int(r['out_tok'] or 0)}out, "
                f"avg={int(r['avg_ms'] or 0)}ms"
            )
            for r in rows
        ]
        self.message_user(request, " | ".join(summary_parts), level=messages.INFO)
