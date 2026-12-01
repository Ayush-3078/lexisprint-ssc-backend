from __future__ import annotations

from django.conf import settings
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.db.models import Q
from django.utils import timezone


class UserItemProgress(models.Model):
    """Per-user per-item FSRS spaced-repetition state and learner flags."""

    class FsrsState(models.IntegerChoices):
        LEARNING = 1, "Learning"
        REVIEW = 2, "Review"
        RELEARNING = 3, "Relearning"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="item_progress",
    )
    item = models.ForeignKey(
        "vocab.VocabItem",
        on_delete=models.CASCADE,
        related_name="user_progress",
    )
    fsrs_card_state = models.JSONField(default=dict, blank=True)
    card_id = models.BigIntegerField(null=True, blank=True)
    state = models.PositiveSmallIntegerField(
        choices=FsrsState.choices,
        default=FsrsState.LEARNING,
    )
    step = models.PositiveSmallIntegerField(null=True, blank=True, default=0)
    due = models.DateTimeField(default=timezone.now)
    stability = models.FloatField(null=True, blank=True)
    difficulty = models.FloatField(null=True, blank=True)
    last_review = models.DateTimeField(null=True, blank=True)
    first_reviewed_at = models.DateTimeField(null=True, blank=True)
    reps = models.PositiveIntegerField(default=0)
    lapses = models.PositiveIntegerField(default=0)
    elapsed_days = models.PositiveIntegerField(default=0)
    scheduled_days = models.PositiveIntegerField(default=0)
    avg_reaction_ms = models.PositiveIntegerField(default=0)
    is_bookmarked = models.BooleanField(default=False)
    is_leech = models.BooleanField(default=False)
    personal_note = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["user", "item"],
                name="uq_study_user_item",
            ),
            models.CheckConstraint(
                condition=Q(state__in=[1, 2, 3]),
                name="chk_study_progress_state_valid",
            ),
            models.CheckConstraint(
                condition=Q(reps__gte=0, lapses__gte=0, avg_reaction_ms__gte=0),
                name="chk_study_progress_counters_nonneg",
            ),
        ]
        indexes = [
            models.Index(fields=["user", "due"], name="idx_study_user_due"),
            models.Index(fields=["user", "state"], name="idx_study_user_state"),
            models.Index(
                fields=["user", "is_leech", "is_bookmarked"],
                name="idx_study_leech_bookmark",
            ),
            models.Index(
                fields=["user", "first_reviewed_at"],
                name="idx_study_user_first_reviewed",
            ),
        ]

    def __str__(self) -> str:
        return f"{self.user.email} -> {self.item.headword} ({self.get_state_display()})"


class ReviewLog(models.Model):
    """Immutable audit trail of every study review event and speed metric."""

    class Rating(models.IntegerChoices):
        AGAIN = 1, "Again"
        HARD = 2, "Hard"
        GOOD = 3, "Good"
        EASY = 4, "Easy"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="review_logs",
    )
    item = models.ForeignKey(
        "vocab.VocabItem",
        on_delete=models.CASCADE,
        related_name="review_logs",
    )
    rating = models.PositiveSmallIntegerField(
        choices=Rating.choices,
        validators=[MinValueValidator(1), MaxValueValidator(4)],
    )
    reaction_ms = models.PositiveIntegerField(default=0)
    state_before = models.PositiveSmallIntegerField(
        choices=UserItemProgress.FsrsState.choices,
    )
    state_after = models.PositiveSmallIntegerField(
        choices=UserItemProgress.FsrsState.choices,
    )
    stability_before = models.FloatField(null=True, blank=True)
    stability_after = models.FloatField(null=True, blank=True)
    scheduled_days = models.PositiveIntegerField(default=0)
    speed_gate_applied = models.BooleanField(default=False)
    source = models.CharField(max_length=20, default="flashcard")
    reviewed_at = models.DateTimeField(default=timezone.now)

    class Meta:
        constraints = [
            models.CheckConstraint(
                condition=Q(rating__gte=1, rating__lte=4),
                name="chk_review_rating_1_4",
            ),
            models.CheckConstraint(
                condition=Q(reaction_ms__gte=0),
                name="chk_review_reaction_ms_nonneg",
            ),
            models.CheckConstraint(
                condition=Q(scheduled_days__gte=0),
                name="chk_review_scheduled_days_nonneg",
            ),
        ]
        indexes = [
            models.Index(fields=["user", "reviewed_at"], name="idx_review_user_reviewed_at"),
        ]

    def __str__(self) -> str:
        return f"{self.user.email} | {self.item.headword} | rating={self.rating}"
