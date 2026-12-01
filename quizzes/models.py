from __future__ import annotations

from django.conf import settings
from django.contrib.postgres.fields import ArrayField
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.db.models import Q
from django.utils import timezone


class QuizPreset(models.Model):
    """Configurable SSC CGL exam marking and timing preset."""

    code = models.SlugField(max_length=40, unique=True)
    name = models.CharField(max_length=120)
    description = models.CharField(max_length=255, blank=True, default="")
    question_count = models.PositiveSmallIntegerField(
        default=25,
        validators=[MinValueValidator(1), MaxValueValidator(100)],
    )
    positive_mark = models.FloatField()
    negative_mark = models.FloatField()
    seconds_per_question = models.PositiveSmallIntegerField(
        default=36,
        validators=[MinValueValidator(5), MaxValueValidator(300)],
    )
    allowed_item_types = ArrayField(
        models.CharField(max_length=20),
        default=list,
    )
    is_active = models.BooleanField(default=True)

    class Meta:
        ordering = ["id"]
        constraints = [
            models.CheckConstraint(
                condition=Q(question_count__gte=1),
                name="chk_quiz_preset_qcount_pos",
            ),
            models.CheckConstraint(
                condition=Q(positive_mark__gt=0.0, negative_mark__gte=0.0),
                name="chk_quiz_preset_marks_valid",
            ),
            models.CheckConstraint(
                condition=Q(seconds_per_question__gte=5),
                name="chk_quiz_preset_spq_min",
            ),
        ]

    def __str__(self) -> str:
        return f"{self.name} (+{self.positive_mark} / -{self.negative_mark})"


class QuizSession(models.Model):
    """Server-timed, server-graded quiz attempt with snapshotted preset rules."""

    class Mode(models.TextChoices):
        MIXED = "mixed", "Mixed (All Types)"
        SYNONYMS = "synonyms", "Synonyms Only"
        ANTONYMS = "antonyms", "Antonyms Only"
        IDIOMS = "idioms", "Idioms Only"
        BOOKMARKED = "bookmarked", "Bookmarked Only"
        LEECHES = "leeches", "Leeches Only"
        WEAK = "weak", "Weak Words"

    class Status(models.TextChoices):
        IN_PROGRESS = "in_progress", "In Progress"
        SUBMITTED = "submitted", "Submitted"
        EXPIRED = "expired", "Expired"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="quiz_sessions",
    )
    preset = models.ForeignKey(
        QuizPreset,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="sessions",
    )
    preset_code = models.CharField(max_length=40)
    preset_name = models.CharField(max_length=120)
    positive_mark = models.FloatField()
    negative_mark = models.FloatField()
    seconds_per_question = models.PositiveSmallIntegerField()
    question_count = models.PositiveSmallIntegerField()

    mode = models.CharField(max_length=20, choices=Mode.choices, default=Mode.MIXED)
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.IN_PROGRESS,
    )
    started_at = models.DateTimeField(default=timezone.now)
    deadline_at = models.DateTimeField()
    finished_at = models.DateTimeField(null=True, blank=True)

    score = models.FloatField(default=0.0)
    max_score = models.FloatField(default=0.0)
    correct_count = models.PositiveIntegerField(default=0)
    wrong_count = models.PositiveIntegerField(default=0)
    skipped_count = models.PositiveIntegerField(default=0)
    total_time_ms = models.PositiveIntegerField(default=0)
    requeued_count = models.PositiveIntegerField(default=0)

    class Meta:
        ordering = ["-started_at"]
        indexes = [
            models.Index(fields=["user", "started_at"], name="idx_quiz_user_started_at"),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(question_count__gte=1),
                name="chk_quiz_session_qcount_pos",
            ),
            models.CheckConstraint(
                condition=Q(correct_count__gte=0, wrong_count__gte=0, skipped_count__gte=0),
                name="chk_quiz_session_counts_nonneg",
            ),
        ]

    def __str__(self) -> str:
        return f"QuizSession({self.id}, {self.user.email}, {self.mode}, {self.status})"


class QuizQuestion(models.Model):
    """Single MCQ question within a QuizSession; correct_index stays server-only."""

    class QuestionType(models.TextChoices):
        FIND_SYNONYM = "find_synonym", "Find Synonym"
        FIND_ANTONYM = "find_antonym", "Find Antonym"
        IDIOM_MEANING = "idiom_meaning", "Idiom Meaning"

    session = models.ForeignKey(
        QuizSession,
        on_delete=models.CASCADE,
        related_name="questions",
    )
    position = models.PositiveSmallIntegerField()
    item = models.ForeignKey(
        "vocab.VocabItem",
        on_delete=models.CASCADE,
        related_name="quiz_questions",
    )
    question_type = models.CharField(max_length=20, choices=QuestionType.choices)
    prompt = models.TextField()
    options = ArrayField(models.TextField(), size=4)
    correct_index = models.PositiveSmallIntegerField(
        validators=[MinValueValidator(0), MaxValueValidator(3)],
    )
    selected_index = models.PositiveSmallIntegerField(
        null=True,
        blank=True,
        validators=[MinValueValidator(0), MaxValueValidator(3)],
    )
    is_correct = models.BooleanField(null=True, blank=True)
    time_spent_ms = models.PositiveIntegerField(default=0)
    answered_at = models.DateTimeField(null=True, blank=True)
    explanation = models.TextField(blank=True, default="")
    distractor_notes = models.JSONField(blank=True, default=dict)

    class Meta:
        ordering = ["position"]
        constraints = [
            models.UniqueConstraint(
                fields=["session", "position"],
                name="uq_quiz_question_session_pos",
            ),
            models.UniqueConstraint(
                fields=["session", "item"],
                name="uq_quiz_question_session_item",
            ),
            models.CheckConstraint(
                condition=Q(correct_index__gte=0, correct_index__lte=3),
                name="chk_quiz_correct_index_0_3",
            ),
            models.CheckConstraint(
                condition=Q(selected_index__isnull=True)
                | Q(selected_index__gte=0, selected_index__lte=3),
                name="chk_quiz_selected_index_0_3",
            ),
            models.CheckConstraint(
                condition=Q(options__len=4),
                name="chk_quiz_options_len_4",
            ),
        ]

    def __str__(self) -> str:
        return f"Q{self.position} (Session {self.session_id}): {self.item.headword}"
