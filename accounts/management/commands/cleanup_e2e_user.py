from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from accounts.models import User


class Command(BaseCommand):
    help = "Delete a dedicated temporary E2E user (@e2e.lexisprint.local) after Playwright runs."

    def add_arguments(self, parser) -> None:
        parser.add_argument("email", type=str, help="Temporary E2E user email to remove.")

    def handle(self, *args, **options) -> None:
        email = options["email"].strip().lower()
        if not email.endswith("@e2e.lexisprint.local"):
            raise CommandError(
                "Refusing to delete non-E2E user. Email must end with '@e2e.lexisprint.local'."
            )
        deleted_count, _ = User.objects.filter(email=email).delete()
        self.stdout.write(f"Deleted {deleted_count} row(s) for {email}")
