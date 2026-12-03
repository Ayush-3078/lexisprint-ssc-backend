from __future__ import annotations

import json

from django.core.management.base import BaseCommand, CommandError

from llm_pipeline.services import promote_candidates


class Command(BaseCommand):
    help = "Atomically promote APPROVED LLMCandidate rows into VocabItem and write LLMPromotionAuditLog."

    def add_arguments(self, parser):
        parser.add_argument("--job-id", type=int, default=None, help="Promote only APPROVED candidates for this job id.")
        parser.add_argument(
            "--candidate-id",
            type=int,
            action="append",
            default=None,
            help="Specific APPROVED candidate id to promote (repeatable).",
        )
        parser.add_argument("--dry-run", action="store_true", help="Preview APPROVED candidates ready for promotion.")

    def handle(self, *args, **options):
        try:
            summary = promote_candidates(
                candidate_ids=options["candidate_id"],
                job_id=options["job_id"],
                dry_run=options["dry_run"],
            )
        except ValueError as exc:
            raise CommandError(str(exc)) from exc

        self.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False))
