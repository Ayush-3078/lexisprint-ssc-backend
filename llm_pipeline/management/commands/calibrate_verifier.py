from __future__ import annotations

import json

from django.core.management.base import BaseCommand, CommandError

from llm_gateway.types import LLMError
from llm_pipeline.prompts import VALID_PROMPT_VERSIONS
from llm_pipeline.services import run_calibration


class Command(BaseCommand):
    help = "Run deterministic + cross-family LLM verifier calibration against data/llm/golden_set.json."

    def add_arguments(self, parser):
        parser.add_argument("--only", choices=("negatives", "positives"), default=None, help="Filter golden set to negatives or positives.")
        parser.add_argument("--offset", type=int, default=0, help="Start offset into filtered golden set (default: 0).")
        parser.add_argument("--limit", type=int, default=None, help="Optional limit on golden-set cases to run.")
        parser.add_argument(
            "--resume",
            nargs="?",
            const="latest",
            default=None,
            help="Resume an interrupted calibration run (pass path or omit value for latest file in docs/audit_data/).",
        )
        parser.add_argument(
            "--pace-seconds",
            type=float,
            default=20.0,
            help="Seconds to sleep between live LLM calls to respect TPM limits (default: 20).",
        )
        parser.add_argument("--seed", type=int, default=42, help="Seed forwarded to provider if supported (default: 42).")
        parser.add_argument("--temperature", type=float, default=0.1, help="Sampling temperature (default: 0.1).")
        parser.add_argument("--repeats", type=int, default=2, help="Runs per case to measure verdict instability (default: 2).")
        parser.add_argument(
            "--prompt-version",
            default="v2",
            choices=VALID_PROMPT_VERSIONS,
            help="Verifier prompt/rubric version (default: v2).",
        )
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
                only=options["only"],
                offset=options["offset"],
                limit=options["limit"],
                resume=options["resume"],
                pace_seconds=options["pace_seconds"],
                seed=options["seed"],
                temperature=options["temperature"],
                repeats=options["repeats"],
                prompt_version=options["prompt_version"],
                dry_run=options["dry_run"],
                generator_family=options["generator_family"],
            )
        except (FileNotFoundError, ValueError, LLMError) as exc:
            raise CommandError(str(exc)) from exc

        if options["json"] or options["dry_run"]:
            self.stdout.write(json.dumps(result, indent=2, ensure_ascii=False))
            return

        orig = result.get("original_24")
        full = result["full_36"]
        self.stdout.write(f"=== Verifier Calibration Summary ({result['status']}) ===")
        self.stdout.write(f"Saved incremental report: {result['output_file']}")
        if orig:
            self.stdout.write(
                f"Original-24 [{orig['status']}]: negatives caught={orig['negatives_caught']}/{orig['negatives_total']} | "
                f"positives falsely flagged={orig['positives_falsely_flagged']}/{orig['positives_total']}"
            )
        self.stdout.write(
            f"Full-Set [{full['status']}]: negatives caught={full['negatives_caught']}/{full['negatives_total']} "
            f"({full['catch_rate']:.1%}) | positives falsely flagged={full['positives_falsely_flagged']}/{full['positives_total']} "
            f"({full['false_alarm_rate']:.1%})" if full["catch_rate"] is not None and full["false_alarm_rate"] is not None else
            f"Full-Set [{full['status']}]: negatives={full['negatives_caught']}/{full['negatives_total']}, positives_fa={full['positives_falsely_flagged']}/{full['positives_total']}"
        )
        self.stdout.write(
            f"Mean scores: negatives={result['mean_score_negatives']} | positives={result['mean_score_positives']}"
        )
        self.stdout.write(
            f"Stability (repeats={options['repeats']}): disagreements={result['disagreement_count']}/{result['instability_cases']} "
            f"(instability={result['instability_rate']:.1%})"
        )
        self.stdout.write(f"Per-flag recall: {result['per_flag_recall']}")
        if result["misses"]:
            self.stdout.write("Misses / False Alarms:")
            for miss in result["misses"]:
                self.stdout.write(
                    f"  - {miss['id']} (score={miss['verifier_score']}, flags={miss['critical_flags']}, "
                    f"hindi={miss['hindi_gloss_verdict']}): {miss['reasoning']}"
                )
