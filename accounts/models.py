from __future__ import annotations

from django.conf import settings
from django.contrib.auth.base_user import BaseUserManager
from django.contrib.auth.models import AbstractUser
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.db.models import Q
from django.db.models.functions import Lower
from django.utils import timezone


class UserManager(BaseUserManager):
    """Custom manager for email-authenticated User model."""

    use_in_migrations = True

    @classmethod
    def normalize_email(cls, email: str | None) -> str:
        return (email or "").strip().lower()

    def _create_user(self, email: str, password: str | None, **extra_fields) -> "User":
        if not email or not email.strip():
            raise ValueError("An email address must be provided.")
        normalized = self.normalize_email(email)
        user = self.model(email=normalized, **extra_fields)
        user.set_password(password)
        user.save(using=self._db)
        return user

    def create_user(self, email: str, password: str | None = None, **extra_fields) -> "User":
        extra_fields.setdefault("is_staff", False)
        extra_fields.setdefault("is_superuser", False)
        return self._create_user(email, password, **extra_fields)

    def create_superuser(self, email: str, password: str | None = None, **extra_fields) -> "User":
        extra_fields.setdefault("is_staff", True)
        extra_fields.setdefault("is_superuser", True)
        extra_fields.setdefault("is_active", True)

        if extra_fields.get("is_staff") is not True:
            raise ValueError("Superuser must have is_staff=True.")
        if extra_fields.get("is_superuser") is not True:
            raise ValueError("Superuser must have is_superuser=True.")
        return self._create_user(email, password, **extra_fields)


class User(AbstractUser):
    """Email-based user model with integrated daily study streak fields."""

    username = None
    email = models.EmailField(unique=True, max_length=254)
    email_verified = models.BooleanField(default=False)
    name = models.CharField(max_length=150, blank=True, default="")
    display_name = models.CharField(max_length=150, blank=True, default="")

    current_streak = models.PositiveIntegerField(default=0)
    longest_streak = models.PositiveIntegerField(default=0)
    last_study_date = models.DateField(null=True, blank=True)
    streak_freezes = models.PositiveSmallIntegerField(default=0)
    streak_freeze_used_on = models.DateField(null=True, blank=True)
    xp_total = models.PositiveIntegerField(default=0)

    USERNAME_FIELD = "email"
    REQUIRED_FIELDS: list[str] = []

    objects = UserManager()

    class Meta:
        constraints = [
            models.UniqueConstraint(
                Lower("email"),
                name="uq_accounts_user_email_ci",
            ),
        ]

    def save(self, *args, **kwargs) -> None:
        self.email = UserManager.normalize_email(self.email)
        super().save(*args, **kwargs)

    def get_display_name(self) -> str:
        if self.display_name and self.display_name.strip():
            return self.display_name.strip()
        if self.name and self.name.strip():
            return self.name.strip()
        return self.email.split("@")[0] if self.email else "Learner"

    def __str__(self) -> str:
        return self.email


class UserPreference(models.Model):
    """Per-user study configuration and onboarding state."""

    class TargetExam(models.TextChoices):
        TIER1 = "tier1", "SSC CGL Tier 1"
        TIER2 = "tier2", "SSC CGL Tier 2"
        BOTH = "both", "Both Tier 1 & Tier 2"

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="preference",
    )
    target_exam = models.CharField(
        max_length=10,
        choices=TargetExam.choices,
        default=TargetExam.BOTH,
    )
    daily_new_limit = models.PositiveSmallIntegerField(
        default=20,
        validators=[MinValueValidator(5), MaxValueValidator(50)],
    )
    daily_review_limit = models.PositiveSmallIntegerField(
        default=100,
        validators=[MinValueValidator(10), MaxValueValidator(500)],
    )
    desired_retention = models.FloatField(
        default=0.90,
        validators=[MinValueValidator(0.80), MaxValueValidator(0.97)],
    )
    daily_goal_xp = models.PositiveSmallIntegerField(
        default=50,
        validators=[MinValueValidator(20), MaxValueValidator(200)],
    )
    dark_mode = models.BooleanField(default=True)
    onboarding_completed = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.CheckConstraint(
                condition=Q(daily_new_limit__gte=5, daily_new_limit__lte=50),
                name="chk_pref_daily_new_limit_5_50",
            ),
            models.CheckConstraint(
                condition=Q(desired_retention__gte=0.80, desired_retention__lte=0.97),
                name="chk_pref_desired_retention_range",
            ),
            models.CheckConstraint(
                condition=Q(daily_goal_xp__gte=20, daily_goal_xp__lte=200),
                name="chk_pref_daily_goal_xp_20_200",
            ),
        ]

    def __str__(self) -> str:
        return f"Preferences({self.user.email})"


DEFAULT_FOCUS_TRACKS = ["synonyms", "antonyms", "ows", "idioms"]


class LearnerProfile(models.Model):
    """Separate learner profile capturing goals, proficiency, and focus track weighting."""

    class LearningReason(models.TextChoices):
        SSC_CGL = "ssc_cgl", "SSC CGL & Competitive Exams"
        DAILY_FLUENCY = "daily_fluency", "Everyday Fluency & Speaking"
        ACADEMIC_READING = "academic_reading", "Reading & Academic Writing"
        CAREER_INTERVIEWS = "career_interviews", "Career & Job Interviews"
        GENERAL = "general", "Personal Vocabulary Growth"

    class CurrentLevel(models.TextChoices):
        BEGINNER = "beginner", "Beginner (Foundation)"
        INTERMEDIATE = "intermediate", "Intermediate (Expanding)"
        ADVANCED = "advanced", "Advanced (Sharpening Nuance)"

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="learner_profile",
    )
    learning_reason = models.CharField(
        max_length=32,
        choices=LearningReason.choices,
        default=LearningReason.SSC_CGL,
    )
    current_level = models.CharField(
        max_length=20,
        choices=CurrentLevel.choices,
        default=CurrentLevel.BEGINNER,
    )
    focus_tracks = models.JSONField(default=list, blank=True)
    known_topics_note = models.CharField(max_length=400, blank=True, default="")
    learning_goals_note = models.CharField(max_length=400, blank=True, default="")
    weekly_study_days = models.PositiveSmallIntegerField(
        default=5,
        validators=[MinValueValidator(1), MaxValueValidator(7)],
    )
    daily_minutes_goal = models.PositiveSmallIntegerField(
        default=15,
        validators=[MinValueValidator(5), MaxValueValidator(120)],
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def get_focus_tracks(self) -> list[str]:
        valid = {"synonyms", "antonyms", "ows", "idioms"}
        cleaned = [t for t in (self.focus_tracks or []) if t in valid]
        return cleaned if cleaned else list(DEFAULT_FOCUS_TRACKS)

    def __str__(self) -> str:
        return f"LearnerProfile({self.user.email})"


class EmailVerificationOTP(models.Model):
    """Hashed 6-digit OTP verification record for real-app email verification."""

    email = models.EmailField(max_length=254, db_index=True)
    purpose = models.CharField(max_length=24, default="register")
    pending_first_name = models.CharField(max_length=75, blank=True, default="")
    pending_last_name = models.CharField(max_length=75, blank=True, default="")
    pending_name = models.CharField(max_length=150, blank=True, default="")
    code_hash = models.CharField(max_length=128)
    verification_token = models.CharField(max_length=96, blank=True, default="", db_index=True)
    expires_at = models.DateTimeField()
    verified_at = models.DateTimeField(null=True, blank=True)
    consumed_at = models.DateTimeField(null=True, blank=True)
    attempts = models.PositiveSmallIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [
            models.Index(fields=["email", "purpose", "-created_at"], name="idx_otp_email_purpose_recent"),
        ]

    def __str__(self) -> str:
        return f"EmailVerificationOTP({self.email}, verified={bool(self.verified_at)})"


class TrustedDevice(models.Model):
    """Cryptographically backed persistent sign-in and saved-member device token."""

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="trusted_devices",
    )
    selector = models.CharField(max_length=32, unique=True)
    token_hash = models.CharField(max_length=128)
    device_label = models.CharField(max_length=120, blank=True, default="")
    auto_sign_in = models.BooleanField(default=True)
    quick_sign_in = models.BooleanField(default=True)
    last_used_at = models.DateTimeField(default=timezone.now)
    expires_at = models.DateTimeField()
    revoked_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [
            models.Index(fields=["user", "-last_used_at"], name="idx_trusted_device_user_recent"),
        ]

    def is_valid(self) -> bool:
        return (
            self.revoked_at is None
            and self.expires_at > timezone.now()
            and self.user.is_active
        )

    def __str__(self) -> str:
        return f"TrustedDevice({self.user.email}, auto={self.auto_sign_in}, quick={self.quick_sign_in})"
