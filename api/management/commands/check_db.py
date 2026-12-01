from django.core.management.base import BaseCommand, CommandError
from django.db import DatabaseError, connection


class Command(BaseCommand):
    help = "Verify PostgreSQL connection and report version, database, user, and pg_trgm status."

    def handle(self, *args, **options) -> None:
        try:
            with connection.cursor() as cursor:
                cursor.execute("SELECT version()")
                pg_version = cursor.fetchone()[0]

                cursor.execute("SELECT current_database(), current_user")
                current_db, current_user = cursor.fetchone()

                cursor.execute(
                    "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'pg_trgm')"
                )
                has_pg_trgm = bool(cursor.fetchone()[0])
        except DatabaseError as exc:
            raise CommandError(f"Database check failed: {exc}") from exc

        self.stdout.write(self.style.SUCCESS("PostgreSQL connection OK"))
        self.stdout.write(f"  Version:  {pg_version}")
        self.stdout.write(f"  Database: {current_db}")
        self.stdout.write(f"  User:     {current_user}")
        self.stdout.write(f"  pg_trgm:  {'installed' if has_pg_trgm else 'NOT installed'}")
