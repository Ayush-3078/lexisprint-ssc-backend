from __future__ import annotations

import json

from django.core.management.base import BaseCommand, CommandError

from llm_gateway.types import LLMError
from llm_pipeline.services import run_calibration


class Command(BaseCommand):
    help = "Run deterministic + cross-family LLM verifier calibration against data/llm/golden_set.json."

    def add_arguments(self, parser):
        parser.add_argument("--limit", type=int, default=None, help="Optional limit on golden-set cases to run.")
        parser.add_argument(
            "--generator-family",
            default="gpt-oss",
            help="Simulated generator family to exclude during verifier selection (default: gpt-oss).",
        )
        parser.add_argument("--dry-run", action="store_true", help="Inspect golden-set counts without calling LLMs.")
        parser.add_argument("--json", action="store_true", help="Emit full JSON output.")

    def handle(self, *args, **options):
        try:
            result = run_calibration(
                dry_run=options["dry_run"],
                limit=options["limit"],
                generator_family=options["generator_family"],
            )
        except (FileNotFoundError, ValueError, LLMError) as exc:
            raise CommandError(str(exc)) from exc

        if options["json"] or options["dry_run"]:
            self.stdout.write(json.dumps(result, indent=2, ensure_ascii=False))
            return

        self.stdout.write("=== Verifier Calibration Summary ===")
        self.stdout.write(
            f"Total: {result['total_cases']} | TP={result['true_positives']} "
            f"FN={result['false_negatives']} TN={result['true_negatives']} FP={result['false_positives']}"
        )
        self.stdout.write(
            f"Negative catch rate: {result['negative_catch_rate']:.1%} | "
            f"Positive false-rejection rate: {result['positive_false_rejection_rate']:.1%}"
        )
