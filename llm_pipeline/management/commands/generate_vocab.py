from __future__ import annotations

import json

from django.core.management.base import BaseCommand, CommandError

from llm_gateway.types import LLMError
from llm_pipeline.models import LLMGenerationJob
from llm_pipeline.services import ConcurrentJobError, run_generation_job


class Command(BaseCommand):
    help = "Generate new staged vocabulary candidates into LLMCandidate (never directly into VocabItem)."

    def add_arguments(self, parser):
        parser.add_argument("--track", help="Track key in data/llm/topic_plan.json (e.g. ows, idiom, synonym_hard, antonym_hard).")
        parser.add_argument("--difficulty", type=int, help="Target difficulty 1-5 enabled for the track.")
        parser.add_argument("--count", type=int, default=8, help="Total candidates to generate (default: 8).")
        parser.add_argument("--batch-size", type=int, default=8, help="Candidates per LLM call (default: 8).")
        parser.add_argument("--subtopic", default="", help="Optional specific subtopic override.")
        parser.add_argument("--resume-job", type=int, default=None, help="Existing LLMGenerationJob id to resume.")
        parser.add_argument("--dry-run", action="store_true", help="Inspect prompts, targets, and exclusions without calling LLMs.")

    def handle(self, *args, **options):
        track = options["track"]
        difficulty = options["difficulty"]
        resume_job = options["resume_job"]

        if resume_job is not None and (not track or difficulty is None):
            try:
                job = LLMGenerationJob.objects.get(id=resume_job)
            except LLMGenerationJob.DoesNotExist as exc:
                raise CommandError(f"Job #{resume_job} not found.") from exc
            track = track or job.target_track
            if difficulty is None:
                difficulty = job.target_difficulty

        if not track or difficulty is None:
            raise CommandError("--track and --difficulty are required unless --resume-job specifies them.")

        try:
            summary = run_generation_job(
                track=track,
                difficulty=difficulty,
                count=options["count"],
                batch_size=options["batch_size"],
                subtopic=options["subtopic"],
                dry_run=options["dry_run"],
                resume_job_id=resume_job,
            )
        except (ValueError, ConcurrentJobError, LLMError) as exc:
            raise CommandError(str(exc)) from exc

        self.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False))
