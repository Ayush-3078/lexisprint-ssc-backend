"""Django Admin staging review workflow, owner-only guards, Hindi check, and dashboard."""
from __future__ import annotations

from django import forms
from django.contrib import admin, messages
from django.core.exceptions import PermissionDenied, ValidationError
from django.http import HttpRequest, HttpResponse, HttpResponseRedirect
from django.shortcuts import get_object_or_404, render
from django.urls import path, reverse
from django.utils import timezone
from django.utils.html import format_html, format_html_join

from llm_pipeline.models import LLMCandidate, LLMGenerationJob, LLMPromotionAuditLog
from llm_pipeline.services import compute_pipeline_report, promote_candidates
from llm_pipeline.state_machine import IllegalStateTransition, transition_candidate
from llm_pipeline.validators import validate_candidate_against_db
from vocab.utils import normalize_headword


def _assert_interactive_owner_post(
    request: HttpRequest, *, require_action_form: bool = False
) -> None:
    """Enforce that approve/reject/promote actions run only from an interactive superuser Admin POST."""
    if request.method != "POST":
        raise PermissionDenied("Admin review actions require HTTP POST.")
    user = getattr(request, "user", None)
    if not (user and user.is_authenticated and user.is_active and user.is_superuser):
        raise PermissionDenied("Only an active superuser may approve, reject, or promote candidates.")
    if request.META.get("HTTP_AUTHORIZATION"):
        raise PermissionDenied("Token/scripted HTTP Authorization is forbidden on Admin review actions.")
    session = getattr(request, "session", None)
    if not (session and session.session_key):
        raise PermissionDenied("Interactive Django Admin session is required.")
    if require_action_form:
        if "action" not in request.POST or not request.POST.getlist(admin.helpers.ACTION_CHECKBOX_NAME):
            raise PermissionDenied("Action must be submitted from the Django Admin action form.")


class HasWarningsFilter(admin.SimpleListFilter):
    title = "deterministic warnings"
    parameter_name = "has_warnings"

    def lookups(self, request, model_admin):
        return (
            ("yes", "Has warnings"),
            ("no", "No warnings"),
        )

    def queryset(self, request, queryset):
        if self.value() == "yes":
            return queryset.exclude(deterministic_warnings=[])
        if self.value() == "no":
            return queryset.filter(deterministic_warnings=[])
        return queryset


class ScoreRangeFilter(admin.SimpleListFilter):
    title = "verifier score range"
    parameter_name = "score_range"

    def lookups(self, request, model_admin):
        return (
            ("high", "High (>= 0.80)"),
            ("medium", "Medium (0.65 - 0.79)"),
            ("low", "Low (< 0.65)"),
            ("unscored", "Unscored"),
        )

    def queryset(self, request, queryset):
        val = self.value()
        if val == "high":
            return queryset.filter(verifier_score__gte=0.80)
        if val == "medium":
            return queryset.filter(verifier_score__gte=0.65, verifier_score__lt=0.80)
        if val == "low":
            return queryset.filter(verifier_score__lt=0.65)
        if val == "unscored":
            return queryset.filter(verifier_score__isnull=True)
        return queryset


class LLMCandidateAdminForm(forms.ModelForm):
    """Validates inline edits, Hindi gloss confirmation, and state transitions."""

    hindi_gloss_checked = forms.BooleanField(
        required=False,
        label="I have checked the Hindi gloss",
        help_text="Required before saving state as APPROVED.",
    )

    class Meta:
        model = LLMCandidate
        fields = ("headword", "item_type", "payload", "hindi_gloss_checked", "state", "review_notes")

    def clean(self):
        cleaned = super().clean()
        payload = cleaned.get("payload")
        target_state = cleaned.get("state")
        hindi_checked = bool(cleaned.get("hindi_gloss_checked"))

        if self.instance and self.instance.pk:
            batch_hws = list(
                LLMCandidate.objects.filter(job_id=self.instance.job_id)
                .exclude(id=self.instance.id)
                .values_list("headword", "item_type")
            )
            action_type = self.instance.action_type
            target_item = self.instance.target_item
            old_state = self.instance.state
        else:
            batch_hws = []
            action_type = LLMCandidate.ActionType.CREATE_ITEM
            target_item = None
            old_state = None

        val_res = validate_candidate_against_db(
            action_type=action_type,
            payload=payload,
            target_item=target_item,
            batch_headwords=batch_hws,
        )
        self._validation_result = val_res

        if isinstance(payload, dict) and action_type == LLMCandidate.ActionType.CREATE_ITEM:
            new_hw = str(payload.get("headword") or cleaned.get("headword") or "").strip()
            new_type = str(payload.get("item_type") or cleaned.get("item_type") or "").strip().lower()
            if new_hw:
                cleaned["headword"] = new_hw[:255]
            if new_type:
                cleaned["item_type"] = new_type[:20]

        if target_state == LLMCandidate.State.APPROVED:
            if not hindi_checked:
                raise ValidationError(
                    "You must tick 'I have checked the Hindi gloss' before approving this candidate."
                )
            if not val_res.is_valid:
                raise ValidationError(
                    f"Cannot set state to APPROVED while deterministic errors exist: {val_res.errors}"
                )

        if old_state and target_state and target_state != old_state:
            try:
                probe = LLMCandidate(
                    id=self.instance.pk,
                    action_type=action_type,
                    state=old_state,
                    deterministic_errors=val_res.errors,
                    deterministic_warnings=val_res.warnings,
                )
                transition_candidate(probe, target_state, save=False)
            except IllegalStateTransition as exc:
                raise ValidationError(str(exc)) from exc

        return cleaned


@admin.register(LLMCandidate)
class LLMCandidateAdmin(admin.ModelAdmin):
    form = LLMCandidateAdminForm
    list_display = (
        "id",
        "headword",
        "item_type",
        "action_type",
        "state",
        "hindi_gloss_checked",
        "verifier_score",
        "warnings_badge",
        "job",
        "row_actions",
        "created_at",
    )
    list_filter = (
        "state",
        "item_type",
        "action_type",
        "hindi_gloss_checked",
        "job",
        HasWarningsFilter,
        ScoreRangeFilter,
    )
    search_fields = ("headword", "normalized_headword")
    ordering = ("state", "-verifier_score", "-id")
    readonly_fields = (
        "id",
        "job",
        "action_type",
        "target_item",
        "normalized_headword",
        "candidate_preview_or_diff",
        "deterministic_errors",
        "deterministic_warnings",
        "verifier_report_panel",
        "prompt_version",
        "generator_provider",
        "generator_model",
        "generator_family",
        "verifier_provider",
        "verifier_model",
        "verifier_score",
        "reviewed_by",
        "reviewed_at",
        "promoted_item",
        "promoted_at",
        "created_at",
        "updated_at",
    )
    fieldsets = (
        (
            "Candidate Preview / Diff",
            {
                "fields": (
                    "id",
                    "job",
                    "action_type",
                    "target_item",
                    "headword",
                    "normalized_headword",
                    "item_type",
                    "state",
                    "candidate_preview_or_diff",
                )
            },
        ),
        (
            "Validation & Verifier Assessment",
            {
                "fields": (
                    "deterministic_errors",
                    "deterministic_warnings",
                    "prompt_version",
                    "verifier_score",
                    "verifier_report_panel",
                )
            },
        ),
        (
            "Editable Payload & Review",
            {
                "fields": (
                    "payload",
                    "hindi_gloss_checked",
                    "review_notes",
                    "reviewed_by",
                    "reviewed_at",
                    "promoted_item",
                    "promoted_at",
                )
            },
        ),
        (
            "Model Provenance",
            {
                "classes": ("collapse",),
                "fields": (
                    "generator_provider",
                    "generator_model",
                    "generator_family",
                    "verifier_provider",
                    "verifier_model",
                    "created_at",
                    "updated_at",
                ),
            },
        ),
    )
    actions = (
        "approve_selected",
        "reject_selected",
        "promote_approved_selected",
        "send_back_for_reverification",
    )

    def has_add_permission(self, request):
        return False

    @admin.display(description="Warnings")
    def warnings_badge(self, obj: LLMCandidate) -> str:
        err_cnt = len(obj.deterministic_errors or [])
        warn_cnt = len(obj.deterministic_warnings or [])
        if err_cnt:
            return format_html('<span style="color:#b91c1c;font-weight:bold;">{} err</span>', err_cnt)
        if warn_cnt:
            return format_html('<span style="color:#b45309;font-weight:bold;">{} warn</span>', warn_cnt)
        return "Clean"

    @admin.display(description="Actions")
    def row_actions(self, obj: LLMCandidate) -> str:
        if obj.state == LLMCandidate.State.NEEDS_HUMAN_REVIEW:
            approve_url = reverse("admin:llm_pipeline_candidate_approve", args=[obj.id])
            reject_url = reverse("admin:llm_pipeline_candidate_reject", args=[obj.id])
            return format_html(
                '<a class="button" href="{}" style="margin-right:4px;">Approve</a>'
                '<a class="button" href="{}" style="background:#991b1b;">Reject</a>',
                approve_url,
                reject_url,
            )
        return "—"

    @admin.display(description="Verifier Report")
    def verifier_report_panel(self, obj: LLMCandidate) -> str:
        report = obj.verifier_report or {}
        if not report:
            return "No verifier report yet."
        score_rows = []
        for metric in (
            "meaning_accuracy",
            "synonym_antonym_precision",
            "pos_consistency",
            "example_naturalness",
            "ssc_cgl_utility",
            "overall_score",
        ):
            if metric in report:
                score_rows.append(
                    format_html(
                        "<tr><th style='text-align:left;padding:4px 8px;'>{}</th><td style='padding:4px 8px;'>{}</td></tr>",
                        metric,
                        report.get(metric),
                    )
                )

        flags = report.get("critical_flags") or []
        fixes = report.get("suggested_fixes") or []
        similar = report.get("similar_matches") or []
        term_verdicts = report.get("term_verdicts") or []
        removed_terms = report.get("removed_terms") or []
        questionable_terms = report.get("questionable_terms") or []
        hindi_verdict = report.get("hindi_gloss_verdict") or "cannot_judge"
        hindi_reason = report.get("hindi_gloss_reason") or ""
        ling_src = report.get("linguistic_source") or "—"
        reasoning = report.get("reasoning") or ""

        flags_html = (
            format_html_join(", ", "<code>{}</code>", ((f,) for f in flags))
            if flags
            else "None"
        )
        fixes_html = (
            format_html_join("", "<li>{}</li>", ((f,) for f in fixes))
            if fixes
            else "<li>None</li>"
        )
        similar_html = (
            format_html_join(
                "",
                "<li>VocabItem #{}: {} ({}) sim={}</li>",
                ((m.get("id"), m.get("headword"), m.get("item_type"), m.get("similarity")) for m in similar),
            )
            if similar
            else "<li>None</li>"
        )
        tv_html = (
            format_html_join(
                "",
                "<tr><td style='padding:3px 6px;'>{}</td><td style='padding:3px 6px;'><code>{}</code></td>"
                "<td style='padding:3px 6px;'><strong>{}</strong></td><td style='padding:3px 6px;'>{}</td></tr>",
                (
                    (tv.get("field"), tv.get("term"), tv.get("verdict"), tv.get("reason"))
                    for tv in term_verdicts
                    if isinstance(tv, dict)
                ),
            )
            if term_verdicts
            else "<tr><td colspan='4'>None</td></tr>"
        )
        removed_html = (
            format_html_join(
                ", ",
                "<code>{} ({})</code>",
                ((r.get("term"), r.get("field")) for r in removed_terms if isinstance(r, dict)),
            )
            if removed_terms
            else "None"
        )
        questionable_html = (
            format_html_join(
                ", ",
                '<span style="background:#fef3c7;padding:1px 4px;border:1px solid #f59e0b;">{} ({})</span>',
                ((q.get("term"), q.get("field")) for q in questionable_terms if isinstance(q, dict)),
            )
            if questionable_terms
            else "None"
        )

        return format_html(
            '<div style="background:#f8fafc;border:1px solid #cbd5e1;padding:10px;border-radius:4px;">'
            "<p><strong>Prompt Version:</strong> {} | <strong>Linguistic Source:</strong> {}</p>"
            "<table style='margin-bottom:8px;'>{}</table>"
            "<p><strong>Hindi Gloss Verifier Assessment:</strong> <code>{}</code> &mdash; {} "
            "<em>(Admin still treats Hindi gloss as unverified until owner ticks confirmation.)</em></p>"
            "<p><strong>Per-Term Verdicts:</strong></p>"
            "<table style='margin-bottom:8px;border-collapse:collapse;'><thead><tr>"
            "<th style='text-align:left;padding:3px 6px;'>Field</th>"
            "<th style='text-align:left;padding:3px 6px;'>Term</th>"
            "<th style='text-align:left;padding:3px 6px;'>Verdict</th>"
            "<th style='text-align:left;padding:3px 6px;'>Reason</th></tr></thead><tbody>{}</tbody></table>"
            "<p><strong>Removed Wrong Terms (from review copy):</strong> {}</p>"
            "<p><strong>Questionable Terms (highlighted):</strong> {}</p>"
            "<p><strong>Critical Flags:</strong> {}</p>"
            "<p><strong>Reasoning:</strong> {}</p>"
            "<p><strong>Suggested Fixes:</strong></p><ul>{}</ul>"
            "<p><strong>Similar Existing Items:</strong></p><ul>{}</ul>"
            "</div>",
            report.get("prompt_version") or obj.prompt_version,
            ling_src,
            format_html_join("", "{}", ((r,) for r in score_rows)),
            hindi_verdict,
            hindi_reason,
            tv_html,
            removed_html,
            questionable_html,
            flags_html,
            reasoning,
            fixes_html,
            similar_html,
        )

    @staticmethod
    def _render_terms_with_highlights(terms: list, questionable_set: set[str]):
        if not terms:
            return "—"
        rendered = []
        for t in terms:
            s = str(t)
            if s.strip().lower() in questionable_set:
                rendered.append(
                    format_html(
                        '<span style="background:#fef3c7;color:#92400e;border:1px solid #f59e0b;padding:1px 4px;border-radius:3px;">{} [questionable]</span>',
                        s,
                    )
                )
            else:
                rendered.append(format_html("{}", s))
        return format_html_join(", ", "{}", ((r,) for r in rendered))

    @admin.display(description="Preview / Patch Diff")
    def candidate_preview_or_diff(self, obj: LLMCandidate) -> str:
        payload = obj.payload if isinstance(obj.payload, dict) else {}
        report = obj.verifier_report or {}
        hindi_val = payload.get("hindi_gloss", "")
        hindi_banner = format_html(
            '<div style="background:#fef3c7;border:1px solid #f59e0b;color:#78350f;padding:8px 10px;border-radius:4px;margin-bottom:10px;">'
            "<strong>Hindi gloss: owner must check</strong> &mdash; <code>{}</code> "
            "(checked={})"
            "</div>",
            hindi_val or "(empty)",
            "Yes" if obj.hindi_gloss_checked else "No",
        )

        if obj.action_type == LLMCandidate.ActionType.PATCH_ITEM and obj.target_item:
            target = obj.target_item
            rows = []
            for key, proposed in payload.items():
                current_val = getattr(target, key, "")
                rows.append(
                    format_html(
                        "<tr>"
                        "<th style='text-align:left;padding:6px;border-bottom:1px solid #e2e8f0;'>{}</th>"
                        "<td style='padding:6px;border-bottom:1px solid #e2e8f0;color:#64748b;'>{}</td>"
                        "<td style='padding:6px;border-bottom:1px solid #e2e8f0;background:#ecfdf5;'>{}</td>"
                        "</tr>",
                        key,
                        current_val if current_val not in ("", None, []) else "(empty)",
                        proposed,
                    )
                )
            return format_html(
                '<div style="border:1px solid #cbd5e1;padding:10px;border-radius:4px;">'
                "{}"
                "<p><strong>Target:</strong> {} ({}) &mdash; <em>{}</em></p>"
                "<table style='width:100%;border-collapse:collapse;'>"
                "<thead><tr><th style='text-align:left;padding:6px;'>Field</th>"
                "<th style='text-align:left;padding:6px;'>Current Value</th>"
                "<th style='text-align:left;padding:6px;'>Proposed Value</th></tr></thead>"
                "<tbody>{}</tbody></table></div>",
                hindi_banner,
                target.headword,
                target.item_type,
                target.meaning,
                format_html_join("", "{}", ((r,) for r in rows)),
            )

        q_terms = {
            str(q.get("term") or "").strip().lower()
            for q in (report.get("questionable_terms") or [])
            if isinstance(q, dict)
        }
        removed_terms = report.get("removed_terms") or []
        removed_note = (
            format_html(
                '<div style="background:#fee2e2;border:1px solid #ef4444;padding:6px 8px;border-radius:4px;margin-bottom:8px;">'
                "<strong>Removed wrong term(s) from review copy (original preserved in verifier_report):</strong> {}</div>",
                format_html_join(
                    ", ",
                    "<code>{} ({})</code>",
                    ((r.get("term"), r.get("field")) for r in removed_terms if isinstance(r, dict)),
                ),
            )
            if removed_terms
            else ""
        )

        synonyms_html = self._render_terms_with_highlights(payload.get("synonyms") or [], q_terms)
        antonyms_html = self._render_terms_with_highlights(payload.get("antonyms") or [], q_terms)
        examples = payload.get("example_sentences") or []
        examples_html = (
            format_html_join("", "<li>{}</li>", ((e,) for e in examples))
            if examples
            else "<li>—</li>"
        )
        return format_html(
            '<div style="background:#f8fafc;border:1px solid #cbd5e1;padding:12px;border-radius:4px;">'
            "{}{}"
            "<h3 style='margin-top:0;'>{} <small>({}, {}, diff {})</small></h3>"
            "<p><strong>Meaning:</strong> {}</p>"
            "<p><strong>Simple Explanation:</strong> {}</p>"
            "<p><strong>Hindi Gloss:</strong> {}</p>"
            "<p><strong>Synonyms:</strong> {} &nbsp;|&nbsp; <strong>Antonyms:</strong> {}</p>"
            "<p><strong>Examples:</strong></p><ul>{}</ul>"
            "<p><strong>Mnemonic:</strong> {}</p>"
            "<p><strong>Usage Note:</strong> {}</p>"
            "<p><strong>AI Exam Relevance:</strong> {} &mdash; {}</p>"
            "</div>",
            hindi_banner,
            removed_note,
            payload.get("headword", obj.headword),
            payload.get("item_type", obj.item_type),
            payload.get("part_of_speech", "—"),
            payload.get("difficulty", "—"),
            payload.get("meaning", ""),
            payload.get("simple_explanation", "—"),
            hindi_val or "—",
            synonyms_html,
            antonyms_html,
            examples_html,
            payload.get("mnemonic", "—"),
            payload.get("usage_note", "—"),
            payload.get("ai_exam_relevance", "unassessed"),
            payload.get("ai_relevance_note", ""),
        )

    def save_model(self, request, obj: LLMCandidate, form, change):
        val_res = getattr(form, "_validation_result", None)
        if val_res is not None:
            obj.deterministic_errors = list(val_res.errors)
            obj.deterministic_warnings = list(val_res.warnings)
        obj.normalized_headword = normalize_headword(obj.headword)
        if "state" in form.changed_data and obj.state in {
            LLMCandidate.State.APPROVED,
            LLMCandidate.State.HUMAN_REJECTED,
        }:
            obj.reviewed_by = request.user
            obj.reviewed_at = timezone.now()
        super().save_model(request, obj, form, change)
        obj.job.refresh_state_counts()

    def get_urls(self):
        custom = [
            path(
                "dashboard/",
                self.admin_site.admin_view(self.dashboard_view),
                name="llm_pipeline_dashboard",
            ),
            path(
                "<int:candidate_id>/approve/",
                self.admin_site.admin_view(self.approve_one_view),
                name="llm_pipeline_candidate_approve",
            ),
            path(
                "<int:candidate_id>/reject/",
                self.admin_site.admin_view(self.reject_one_view),
                name="llm_pipeline_candidate_reject",
            ),
        ]
        return custom + super().get_urls()

    def dashboard_view(self, request: HttpRequest) -> HttpResponse:
        report = compute_pipeline_report()
        context = {
            **self.admin_site.each_context(request),
            "title": "LLM Pipeline Dashboard",
            "report": report,
        }
        return render(request, "admin/llm_pipeline/dashboard.html", context)

    def approve_one_view(self, request: HttpRequest, candidate_id: int) -> HttpResponse:
        cand = get_object_or_404(LLMCandidate, id=candidate_id)
        if request.method == "POST":
            _assert_interactive_owner_post(request, require_action_form=False)
            hindi_ok = request.POST.get("hindi_gloss_checked") in {"1", "true", "on", "yes"}
            if not hindi_ok:
                self.message_user(
                    request,
                    "Approval blocked: you must tick 'I have checked the Hindi gloss'.",
                    messages.ERROR,
                )
            else:
                notes = request.POST.get("review_notes", "").strip()
                try:
                    cand.hindi_gloss_checked = True
                    cand.save(update_fields=["hindi_gloss_checked", "updated_at"])
                    transition_candidate(
                        cand,
                        LLMCandidate.State.APPROVED,
                        actor=request.user,
                        notes=notes,
                    )
                    cand.job.refresh_state_counts()
                    self.message_user(
                        request,
                        f"Approved candidate #{cand.id} ({cand.headword}).",
                        messages.SUCCESS,
                    )
                    return HttpResponseRedirect(reverse("admin:llm_pipeline_llmcandidate_changelist"))
                except IllegalStateTransition as exc:
                    self.message_user(request, str(exc), messages.ERROR)
                    return HttpResponseRedirect(reverse("admin:llm_pipeline_llmcandidate_changelist"))

        return render(
            request,
            "admin/llm_pipeline/row_decision.html",
            {
                **self.admin_site.each_context(request),
                "title": f"Approve {cand.headword}",
                "candidate": cand,
                "decision_label": "Approve",
                "require_notes": False,
                "show_hindi_check": True,
            },
        )

    def reject_one_view(self, request: HttpRequest, candidate_id: int) -> HttpResponse:
        cand = get_object_or_404(LLMCandidate, id=candidate_id)
        if request.method == "POST":
            _assert_interactive_owner_post(request, require_action_form=False)
            notes = request.POST.get("review_notes", "").strip()
            if not notes:
                self.message_user(request, "Review notes are required when rejecting.", messages.ERROR)
            else:
                try:
                    transition_candidate(
                        cand,
                        LLMCandidate.State.HUMAN_REJECTED,
                        actor=request.user,
                        notes=notes,
                    )
                    cand.job.refresh_state_counts()
                    self.message_user(
                        request,
                        f"Rejected candidate #{cand.id} ({cand.headword}).",
                        messages.SUCCESS,
                    )
                except IllegalStateTransition as exc:
                    self.message_user(request, str(exc), messages.ERROR)
                return HttpResponseRedirect(reverse("admin:llm_pipeline_llmcandidate_changelist"))

        return render(
            request,
            "admin/llm_pipeline/row_decision.html",
            {
                **self.admin_site.each_context(request),
                "title": f"Reject {cand.headword}",
                "candidate": cand,
                "decision_label": "Reject",
                "require_notes": True,
                "show_hindi_check": False,
            },
        )

    @admin.action(description="Approve selected candidates (NEEDS_HUMAN_REVIEW only)")
    def approve_selected(self, request: HttpRequest, queryset):
        _assert_interactive_owner_post(request, require_action_form=True)
        if request.POST.get("apply") == "1":
            hindi_ok = request.POST.get("hindi_gloss_checked") in {"1", "true", "on", "yes"}
            if not hindi_ok:
                self.message_user(
                    request,
                    "Approval blocked: you must tick 'I have checked the Hindi gloss'.",
                    messages.ERROR,
                )
            else:
                approved = 0
                skipped: list[str] = []
                touched_jobs: set[int] = set()
                for cand in queryset:
                    if cand.state != LLMCandidate.State.NEEDS_HUMAN_REVIEW:
                        skipped.append(f"#{cand.id} ({cand.state})")
                        continue
                    try:
                        cand.hindi_gloss_checked = True
                        cand.save(update_fields=["hindi_gloss_checked", "updated_at"])
                        transition_candidate(cand, LLMCandidate.State.APPROVED, actor=request.user)
                        approved += 1
                        touched_jobs.add(cand.job_id)
                    except IllegalStateTransition as exc:
                        skipped.append(f"#{cand.id} ({exc})")

                for jid in touched_jobs:
                    LLMGenerationJob.objects.get(id=jid).refresh_state_counts()

                if approved:
                    self.message_user(request, f"Approved {approved} candidate(s).", messages.SUCCESS)
                if skipped:
                    self.message_user(
                        request,
                        f"Skipped {len(skipped)} ineligible candidate(s): {', '.join(skipped[:8])}",
                        messages.WARNING,
                    )
                return None

        return render(
            request,
            "admin/llm_pipeline/approve_selected.html",
            {
                **self.admin_site.each_context(request),
                "title": "Confirm Hindi Gloss & Approve Selected",
                "queryset": queryset,
                "action_checkbox_name": admin.helpers.ACTION_CHECKBOX_NAME,
            },
        )

    @admin.action(description="Reject selected candidates (with review note)")
    def reject_selected(self, request: HttpRequest, queryset):
        _assert_interactive_owner_post(request, require_action_form=True)
        if request.POST.get("apply") == "1":
            notes = request.POST.get("review_notes", "").strip()
            if not notes:
                self.message_user(request, "Review notes cannot be empty.", messages.ERROR)
            else:
                rejected = 0
                skipped: list[str] = []
                touched_jobs: set[int] = set()
                for cand in queryset:
                    try:
                        transition_candidate(
                            cand,
                            LLMCandidate.State.HUMAN_REJECTED,
                            actor=request.user,
                            notes=notes,
                        )
                        rejected += 1
                        touched_jobs.add(cand.job_id)
                    except IllegalStateTransition as exc:
                        skipped.append(f"#{cand.id} ({exc})")
                for jid in touched_jobs:
                    LLMGenerationJob.objects.get(id=jid).refresh_state_counts()
                if rejected:
                    self.message_user(request, f"Rejected {rejected} candidate(s).", messages.SUCCESS)
                if skipped:
                    self.message_user(
                        request,
                        f"Skipped {len(skipped)} candidate(s): {', '.join(skipped[:8])}",
                        messages.WARNING,
                    )
                return None

        return render(
            request,
            "admin/llm_pipeline/reject_selected.html",
            {
                **self.admin_site.each_context(request),
                "title": "Reject Selected Candidates",
                "queryset": queryset,
                "action_checkbox_name": admin.helpers.ACTION_CHECKBOX_NAME,
            },
        )

    @admin.action(description="Promote selected APPROVED candidates to VocabItem")
    def promote_approved_selected(self, request: HttpRequest, queryset) -> None:
        _assert_interactive_owner_post(request, require_action_form=True)
        approved_ids = list(
            queryset.filter(state=LLMCandidate.State.APPROVED).values_list("id", flat=True)
        )
        if not approved_ids:
            self.message_user(
                request,
                "No selected candidates are in APPROVED state.",
                messages.WARNING,
            )
            return

        result = promote_candidates(candidate_ids=approved_ids, reviewer=request.user)
        if result["promoted"]:
            self.message_user(
                request,
                f"Promoted {result['promoted']} candidate(s) into VocabItem.",
                messages.SUCCESS,
            )
        if result["failed"]:
            self.message_user(
                request,
                f"Failed to promote {len(result['failed'])} candidate(s): {result['failed'][:3]}",
                messages.ERROR,
            )

    @admin.action(description="Send selected back for re-verification")
    def send_back_for_reverification(self, request: HttpRequest, queryset) -> None:
        moved = 0
        skipped: list[str] = []
        touched_jobs: set[int] = set()
        for cand in queryset:
            try:
                transition_candidate(cand, LLMCandidate.State.VERIFYING)
                moved += 1
                touched_jobs.add(cand.job_id)
            except IllegalStateTransition as exc:
                skipped.append(f"#{cand.id} ({exc})")
        for jid in touched_jobs:
            LLMGenerationJob.objects.get(id=jid).refresh_state_counts()
        if moved:
            self.message_user(
                request,
                f"Moved {moved} candidate(s) back to VERIFYING and cleared prior verifier score/report.",
                messages.SUCCESS,
            )
        if skipped:
            self.message_user(
                request,
                f"Skipped {len(skipped)} candidate(s): {', '.join(skipped[:8])}",
                messages.WARNING,
            )


@admin.register(LLMGenerationJob)
class LLMGenerationJobAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "job_type",
        "target_track",
        "target_difficulty",
        "status",
        "rubber_stamp_flagged",
        "requested_count",
        "counts_by_state",
        "total_requests",
        "total_tokens_display",
        "candidates_link",
        "created_at",
    )
    list_filter = ("job_type", "status", "rubber_stamp_flagged", "target_track", "target_difficulty")
    readonly_fields = (
        "id",
        "job_type",
        "target_track",
        "target_difficulty",
        "theme",
        "requested_count",
        "status",
        "prompt_version",
        "generator_provider",
        "generator_model",
        "verifier_provider",
        "verifier_model",
        "counts_by_state",
        "total_requests",
        "total_input_tokens",
        "total_output_tokens",
        "rubber_stamp_flagged",
        "rubber_stamp_note",
        "created_by",
        "created_at",
        "updated_at",
        "started_at",
        "finished_at",
        "error_summary",
    )
    actions = ("cancel_selected_jobs",)

    def has_add_permission(self, request):
        return False

    @admin.display(description="Tokens (In / Out)")
    def total_tokens_display(self, obj: LLMGenerationJob) -> str:
        return f"{obj.total_input_tokens} / {obj.total_output_tokens}"

    @admin.display(description="Candidates")
    def candidates_link(self, obj: LLMGenerationJob) -> str:
        url = reverse("admin:llm_pipeline_llmcandidate_changelist") + f"?job__id__exact={obj.id}"
        return format_html('<a href="{}">View ({})</a>', url, obj.candidates.count())

    @admin.action(description="Cancel selected jobs")
    def cancel_selected_jobs(self, request: HttpRequest, queryset) -> None:
        updated = queryset.filter(
            status__in=[LLMGenerationJob.Status.QUEUED, LLMGenerationJob.Status.RUNNING]
        ).update(status=LLMGenerationJob.Status.CANCELLED, finished_at=timezone.now())
        self.message_user(
            request,
            f"Cancelled {updated} queued/running job(s).",
            messages.SUCCESS if updated else messages.WARNING,
        )


@admin.register(LLMPromotionAuditLog)
class LLMPromotionAuditLogAdmin(admin.ModelAdmin):
    list_display = ("id", "candidate", "promoted_item", "action_type", "reviewer", "created_at")
    list_filter = ("action_type", "created_at")
    readonly_fields = ("id", "candidate", "promoted_item", "action_type", "reviewer", "summary", "created_at")

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False

    def has_delete_permission(self, request, obj=None):
        return False
