from __future__ import annotations

from datetime import timedelta

from django.core.management.base import BaseCommand
from django.utils import timezone

from practice.constants import PRUNE_UNANSWERED_HOURS
from practice.models import PracticeQuestion


class Command(BaseCommand):
    help = "Delete unanswered PracticeQuestion rows older than 24 hours."

    def handle(self, *args, **options) -> None:
        cutoff = timezone.now() - timedelta(hours=PRUNE_UNANSWERED_HOURS)
        deleted_count, _ = PracticeQuestion.objects.filter(
            answered_at__isnull=True,
            created_at__lt=cutoff,
        ).delete()
        self.stdout.write(f"[PRUNE] Deleted {deleted_count} unanswered practice question(s).")
