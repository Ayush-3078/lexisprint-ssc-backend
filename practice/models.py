from __future__ import annotations

from django.conf import settings
from django.contrib.postgres.fields import ArrayField
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.db.models import Q


class PracticeProgress(models.Model):
    """Per-user per-item per-track adaptive mastery state and Mistake Bank membership."""

    class Track(models.TextChoices):
        SYNONYMS = "synonyms", "Synonyms"
        ANTONYMS = "antonyms", "Antonyms"
        OWS = "ows", "One-Word Substitutions"
        IDIOMS = "idioms", "Idioms & Phrases"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="practice_progress",
    )
    item = models.ForeignKey(
        "vocab.VocabItem",
        on_delete=models.CASCADE,
        related_name="practice_progress",
    )
    track = models.CharField(max_length=20, choices=Track.choices)
    attempts = models.PositiveIntegerField(default=0)
    correct_count = models.PositiveIntegerField(default=0)
    wrong_count = models.PositiveIntegerField(default=0)
    correct_streak = models.PositiveIntegerField(default=0)
    mastery_level = models.PositiveSmallIntegerField(
        default=0,
        validators=[MinValueValidator(0), MaxValueValidator(4)],
    )
    in_mistake_bank = models.BooleanField(default=False)
    last_seen_at = models.DateTimeField(null=True, blank=True)
    last_wrong_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["user", "item", "track"],
                name="uq_practice_user_item_track",
            ),
            models.CheckConstraint(
                condition=Q(mastery_level__gte=0, mastery_level__lte=4),
                name="chk_practice_mastery_0_4",
            ),
            models.CheckConstraint(
                condition=Q(
                    attempts__gte=0,
                    correct_count__gte=0,
                    wrong_count__gte=0,
                    correct_streak__gte=0,
                ),
                name="chk_practice_counters_nonneg",
            ),
        ]
        indexes = [
            models.Index(
                fields=["user", "track", "in_mistake_bank"],
                name="idx_prac_user_track_mb",
            ),
            models.Index(
                fields=["user", "track", "last_seen_at"],
                name="idx_prac_user_track_seen",
            ),
        ]

    def __str__(self) -> str:
        return f"{self.user.email} | {self.track} | {self.item.headword} (M{self.mastery_level})"


class PracticeQuestion(models.Model):
    """Server-stored Practice Arena MCQ; correct_index stays server-only until answered."""

    class QuestionType(models.TextChoices):
        FIND_SYNONYM = "find_synonym", "Find Synonym"
        FIND_ANTONYM = "find_antonym", "Find Antonym"
        OWS_WORD = "ows_word", "One-Word Substitution"
        IDIOM_MEANING = "idiom_meaning", "Idiom Meaning"
        FILL_BLANK = "fill_blank", "Fill in the Blank"
        ODD_ONE_OUT = "odd_one_out", "Odd One Out"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="practice_questions",
    )
    item = models.ForeignKey(
        "vocab.VocabItem",
        on_delete=models.CASCADE,
        related_name="practice_questions",
    )
    track = models.CharField(max_length=20, choices=PracticeProgress.Track.choices)
    question_type = models.CharField(max_length=20, choices=QuestionType.choices)
    prompt = models.TextField()
    options = ArrayField(models.TextField(), size=4)
    correct_index = models.PositiveSmallIntegerField(
        validators=[MinValueValidator(0), MaxValueValidator(3)],
    )
    distractor_notes = models.JSONField(blank=True, default=dict)

    selected_index = models.PositiveSmallIntegerField(
        null=True,
        blank=True,
        validators=[MinValueValidator(0), MaxValueValidator(3)],
    )
    is_correct = models.BooleanField(null=True, blank=True)
    time_ms = models.PositiveIntegerField(
        default=0,
        validators=[MinValueValidator(0), MaxValueValidator(120_000)],
    )
    xp_awarded = models.PositiveIntegerField(default=0)
    was_mistake_bank = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    answered_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at", "-id"]
        constraints = [
            models.CheckConstraint(
                condition=Q(options__len=4),
                name="chk_prac_q_options_len_4",
            ),
            models.CheckConstraint(
                condition=Q(correct_index__gte=0, correct_index__lte=3),
                name="chk_prac_q_correct_index_0_3",
            ),
            models.CheckConstraint(
                condition=Q(selected_index__isnull=True)
                | Q(selected_index__gte=0, selected_index__lte=3),
                name="chk_prac_q_selected_index_0_3",
            ),
            models.CheckConstraint(
                condition=Q(time_ms__gte=0, time_ms__lte=120_000),
                name="chk_prac_q_time_ms_0_120k",
            ),
        ]
        indexes = [
            models.Index(fields=["user", "answered_at"], name="idx_prac_q_user_answered"),
            models.Index(
                fields=["user", "track", "answered_at"],
                name="idx_prac_q_user_track_ans",
            ),
            models.Index(fields=["answered_at", "created_at"], name="idx_prac_q_prune"),
        ]

    def __str__(self) -> str:
        return f"PracticeQ({self.id}, {self.track}, {self.item.headword})"
