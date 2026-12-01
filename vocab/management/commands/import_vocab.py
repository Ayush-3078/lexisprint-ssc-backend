from __future__ import annotations

from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from vocab.services.importer import import_vocab_file


class Command(BaseCommand):
    help = "Validate and idempotently import vocabulary & idiom items from JSON or CSV."

    def add_arguments(self, parser) -> None:
        parser.add_argument("path", type=str, help="Path to JSON or CSV file.")
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Validate and compute counts without writing to the database.",
        )
        parser.add_argument(
            "--format",
            choices=["json", "csv"],
            default=None,
            help="Override input file format (auto-detected from extension by default).",
        )
        parser.add_argument(
            "--strict",
            action="store_true",
            help="Abort the entire import if any row fails validation.",
        )

    def handle(self, *args, **options) -> None:
        input_path = Path(options["path"])
        try:
            report = import_vocab_file(
                input_path,
                fmt=options["format"],
                dry_run=options["dry_run"],
                strict=options["strict"],
            )
        except (FileNotFoundError, ValueError) as exc:
            raise CommandError(str(exc)) from exc

        mode_label = "DRY RUN" if report.dry_run else "IMPORT"
        self.stdout.write(
            f"[{mode_label}] created={report.created} updated={report.updated} "
            f"unchanged={report.unchanged} rejected={report.rejected}"
        )

        for w in report.warnings:
            hint = f" ({w.headword})" if w.headword else ""
            self.stderr.write(f"  WARN Row {w.row}{hint}: {w.reason}")

        for err in report.errors:
            hint = f" ({err.headword})" if err.headword else ""
            self.stderr.write(f"  Row {err.row}{hint}: {err.reason}")

        if report.aborted:
            raise CommandError(
                f"Strict mode enabled: aborted due to {report.rejected} rejected row(s)."
            )
