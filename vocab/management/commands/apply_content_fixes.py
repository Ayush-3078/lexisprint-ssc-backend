"""Management command to preview or apply curated Phase 0 content fixes."""
from __future__ import annotations

import json
from pathlib import Path

from django.core.exceptions import ValidationError
from django.core.management.base import BaseCommand, CommandError

from vocab.services.fixer import apply_content_fixes_file


class Command(BaseCommand):
    help = "Apply idempotent content fixes from a JSON manifest in a single transaction."

    def add_arguments(self, parser) -> None:
        parser.add_argument("path", type=str, help="Path to content fixes JSON file.")
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Preview full before/after diff and roll back without saving to database.",
        )
        parser.add_argument(
            "--log-path",
            type=str,
            default=None,
            help="Optional custom path for JSON diff log (used on non-dry-run).",
        )

    def handle(self, *args, **options) -> None:
        fix_path = Path(options["path"])
        log_path = Path(options["log_path"]) if options["log_path"] else None
        try:
            report = apply_content_fixes_file(
                fix_path,
                dry_run=options["dry_run"],
                log_path=log_path,
            )
        except (FileNotFoundError, ValueError, json.JSONDecodeError, ValidationError) as exc:
            raise CommandError(str(exc)) from exc

        label = "DRY RUN" if report.dry_run else "APPLIED"
        self.stdout.write(
            f"[{label}] total={report.total_fixes} updated={report.updated} "
            f"unchanged={report.unchanged} warnings={report.warnings_count}"
        )

        for diff in report.diffs:
            status_tag = "CHANGED" if diff.changed else "UNCHANGED"
            self.stdout.write(
                f"\n--- [{status_tag}] id={diff.item_id} {diff.headword} ({diff.item_type}) ---"
            )
            self.stdout.write(f"  Reason: {diff.reason}")
            self.stdout.write(f"  Current POS: {diff.before['part_of_speech']!r} -> After POS: {diff.after['part_of_speech']!r}")
            if diff.before["synonyms"] or diff.after["synonyms"]:
                self.stdout.write(f"  Before synonyms: {diff.before['synonyms']}")
                self.stdout.write(f"  After  synonyms: {diff.after['synonyms']}")
            if diff.before["antonyms"] or diff.after["antonyms"]:
                self.stdout.write(f"  Before antonyms: {diff.before['antonyms']}")
                self.stdout.write(f"  After  antonyms: {diff.after['antonyms']}")
            if "example_sentences" in diff.changed_fields or diff.item_type == "idiom":
                self.stdout.write(f"  Before examples: {diff.before['example_sentences']}")
                self.stdout.write(f"  After  examples: {diff.after['example_sentences']}")
            for w in diff.warnings:
                self.stderr.write(f"  WARN ({diff.headword}): {w}")

        if report.log_path:
            self.stdout.write(f"\nWrote fix log to {report.log_path}")
