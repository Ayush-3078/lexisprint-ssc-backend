from __future__ import annotations

import json
import sys

from django.core.management.base import BaseCommand, CommandError

from llm_pipeline.services import promote_candidates


class Command(BaseCommand):
    help = (
        "Owner-only: atomically promote APPROVED LLMCandidate rows into VocabItem. "
        "Requires --i-am-the-human-reviewer AND an interactive TTY confirmation."
    )

    def add_arguments(self, parser):
        parser.add_argument("--job-id", type=int, default=None, help="Promote only APPROVED candidates for this job id.")
        parser.add_argument(
            "--candidate-id",
            type=int,
            action="append",
            default=None,
            help="Specific APPROVED candidate id to promote (repeatable).",
        )
        parser.add_argument(
            "--i-am-the-human-reviewer",
            action="store_true",
            help="Explicit attestation that the human owner has reviewed and approved these candidates.",
        )
        parser.add_argument("--dry-run", action="store_true", help="Preview APPROVED candidates ready for promotion.")

    def handle(self, *args, **options):
        if options["dry_run"]:
            summary = promote_candidates(
                candidate_ids=options["candidate_id"],
                job_id=options["job_id"],
                dry_run=True,
            )
            self.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False))
            return

        if not options["i_am_the_human_reviewer"]:
            raise CommandError(
                "Refusing promote_candidates: --i-am-the-human-reviewer is required. "
                "Promotion is strictly owner-only."
            )

        if not sys.stdin.isatty():
            raise CommandError(
                "Refusing promote_candidates: stdin is not an interactive terminal (TTY). "
                "This command must be run manually by the owner in an interactive terminal."
            )

        self.stdout.write(
            "Owner-only promotion gate: type 'PROMOTE AS OWNER' and press Enter to proceed: "
        )
        confirmation = sys.stdin.readline().strip()
        if confirmation != "PROMOTE AS OWNER":
            raise CommandError("Aborted: interactive confirmation did not match 'PROMOTE AS OWNER'.")

        try:
            summary = promote_candidates(
                candidate_ids=options["candidate_id"],
                job_id=options["job_id"],
                dry_run=False,
            )
        except ValueError as exc:
            raise CommandError(str(exc)) from exc

        self.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False))
