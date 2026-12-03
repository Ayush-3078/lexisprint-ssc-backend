from __future__ import annotations

import json

from django.core.management.base import BaseCommand, CommandError

from llm_gateway.types import LLMError
from llm_pipeline.services import ConcurrentJobError, run_enrichment_job


class Command(BaseCommand):
    help = "Generate missing-field patch_item enrichment candidates for curated/promoted VocabItems."

    def add_arguments(self, parser):
        parser.add_argument("--limit", type=int, default=20, help="Max existing items to enrich (default: 20).")
        parser.add_argument("--item-type", default=None, help="Optional item_type filter (synonym, antonym, idiom, ows).")
        parser.add_argument("--fields", default="", help="Comma-separated list of fields to consider filling.")
        parser.add_argument("--resume-job", type=int, default=None, help="Existing ENRICH_EXISTING job id to resume.")
        parser.add_argument("--dry-run", action="store_true", help="Show eligible items and missing fields without calling LLMs.")

    def handle(self, *args, **options):
        raw_fields = (options["fields"] or "").strip()
        field_list = [f.strip() for f in raw_fields.split(",") if f.strip()] if raw_fields else None

        try:
            summary = run_enrichment_job(
                limit=options["limit"],
                item_type=options["item_type"],
                fields=field_list,
                dry_run=options["dry_run"],
                resume_job_id=options["resume_job"],
            )
        except (ValueError, ConcurrentJobError, LLMError) as exc:
            raise CommandError(str(exc)) from exc

        self.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False))
