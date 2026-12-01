from __future__ import annotations

from django.conf import settings
from django.contrib.auth.base_user import BaseUserManager
from django.contrib.auth.models import AbstractUser
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.db.models import Q
from django.db.models.functions import Lower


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
