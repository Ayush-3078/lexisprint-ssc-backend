from __future__ import annotations

import json

from django.core.management.base import BaseCommand, CommandError

from llm_gateway.types import LLMError
from llm_pipeline.prompts import VALID_PROMPT_VERSIONS
from llm_pipeline.services import verify_candidates


class Command(BaseCommand):
    help = "Run cross-family LLM verification on DET_PASSED candidates."

    def add_arguments(self, parser):
        parser.add_argument("--job-id", type=int, default=None, help="Restrict verification to one LLMGenerationJob id.")
        parser.add_argument("--limit", type=int, default=50, help="Maximum DET_PASSED candidates to verify (default: 50).")
        parser.add_argument(
            "--prompt-version",
            default="v2",
            choices=VALID_PROMPT_VERSIONS,
            help="Verifier prompt/rubric version to run (default: v2).",
        )
        parser.add_argument("--dry-run", action="store_true", help="Count eligible DET_PASSED candidates without calling LLMs.")

    def handle(self, *args, **options):
        try:
            summary = verify_candidates(
                job_id=options["job_id"],
                limit=options["limit"],
                prompt_version=options["prompt_version"],
                dry_run=options["dry_run"],
            )
        except (ValueError, LLMError) as exc:
            raise CommandError(str(exc)) from exc

        self.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False))
