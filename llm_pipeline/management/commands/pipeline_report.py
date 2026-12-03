from __future__ import annotations

import json

from django.core.management.base import BaseCommand

from llm_pipeline.services import compute_pipeline_report


class Command(BaseCommand):
    help = "Report inventory counts, topic_plan coverage, staging queue, calibration, rubber-stamping, and daily LLM usage."

    def add_arguments(self, parser):
        parser.add_argument("--json", action="store_true", help="Emit raw JSON report.")

    def handle(self, *args, **options):
        report = compute_pipeline_report()
        if options["json"]:
            self.stdout.write(json.dumps(report, indent=2, ensure_ascii=False))
            return

        self.stdout.write("=== LexiSprint LLM Pipeline Report ===")
        self.stdout.write(f"VocabItem total: {report['vocab_total']}")
        self.stdout.write(f"  By content_source: {report['vocab_by_content_source']}")
        self.stdout.write(f"  LLM-promoted awaiting owner_verified: {report['unverified_llm_promoted']}")
        self.stdout.write("  By item_type & content_source:")
        for item_type, sources in sorted(report["vocab_by_type_and_source"].items()):
            self.stdout.write(f"    {item_type}: {sources}")

        self.stdout.write("Track Progress vs topic_plan.json:")
        for track_name, info in report["track_progress"].items():
            if not info["enabled"]:
                self.stdout.write(f"  {track_name}: DISABLED (target={info['target_new_items']})")
            else:
                self.stdout.write(
                    f"  {track_name}: promoted={info['promoted']}/{info['target_new_items']}, "
                    f"staged_open={info['staged_open']} (diffs={info['difficulties']})"
                )

        self.stdout.write(f"Candidates by state: {report['candidates_by_state']}")
        self.stdout.write(f"Jobs by status: {report['jobs_by_status']}")
        if report["rubber_stamp_flagged_jobs"]:
            self.stdout.write("WARNING — Rubber-stamp flagged jobs:")
            for j in report["rubber_stamp_flagged_jobs"]:
                self.stdout.write(f"  Job #{j['id']} ({j['target_track']}): {j['note']}")
        else:
            self.stdout.write("Rubber-stamp guard: clean (no flagged batches)")

        cal = report.get("latest_calibration")
        if cal:
            self.stdout.write(
                f"Latest calibration ({cal['file']}, {cal['timestamp_utc']}): "
                f"overall_pass={cal['overall_pass']}, instability_rate={cal['instability_rate']}, "
                f"orig_24={cal['original_24']}, full_36={cal['full_36']}"
            )
        else:
            self.stdout.write("Latest calibration: (none recorded yet)")

        usage = report["daily_usage"]
        self.stdout.write(
            f"Daily LLM usage ({usage['date']}): "
            f"requests={usage['requests']}/{usage['request_cap']}, "
            f"tokens={usage['tokens']}/{usage['token_cap']}"
        )
