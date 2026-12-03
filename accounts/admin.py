from django.contrib import admin
from django.contrib.auth.admin import UserAdmin as BaseUserAdmin
from django.contrib.auth.forms import UserChangeForm, UserCreationForm

from accounts.models import EmailVerificationOTP, LearnerProfile, TrustedDevice, User, UserPreference


class EmailUserCreationForm(UserCreationForm):
    class Meta(UserCreationForm.Meta):
        model = User
        fields = ("email", "name")


class EmailUserChangeForm(UserChangeForm):
    class Meta(UserChangeForm.Meta):
        model = User
        fields = "__all__"


class UserPreferenceInline(admin.StackedInline):
    model = UserPreference
    can_delete = False
    extra = 0
    readonly_fields = ("created_at", "updated_at")


@admin.register(User)
class UserAdmin(BaseUserAdmin):
    form = EmailUserChangeForm
    add_form = EmailUserCreationForm

    list_display = ("email", "name", "is_staff", "is_active", "current_streak", "last_study_date")
    list_filter = ("is_staff", "is_superuser", "is_active")
    search_fields = ("email", "name")
    ordering = ("email",)
    readonly_fields = ("last_login", "date_joined")
    inlines = [UserPreferenceInline]

    fieldsets = (
        (None, {"fields": ("email", "password")}),
        ("Personal info", {"fields": ("name",)}),
        ("Study Streaks", {"fields": ("current_streak", "longest_streak", "last_study_date")}),
        ("Permissions", {"fields": ("is_active", "is_staff", "is_superuser", "groups", "user_permissions")}),
        ("Important dates", {"fields": ("last_login", "date_joined")}),
    )
    add_fieldsets = (
        (
            None,
            {
                "classes": ("wide",),
                "fields": ("email", "name", "password1", "password2", "is_staff", "is_active"),
            },
        ),
    )


@admin.register(UserPreference)
class UserPreferenceAdmin(admin.ModelAdmin):
    list_display = (
        "user",
        "target_exam",
        "daily_new_limit",
        "desired_retention",
        "onboarding_completed",
        "updated_at",
    )
    list_filter = ("target_exam", "onboarding_completed", "dark_mode")
    search_fields = ("user__email",)
    readonly_fields = ("created_at", "updated_at")


@admin.register(LearnerProfile)
class LearnerProfileAdmin(admin.ModelAdmin):
    list_display = (
        "user",
        "learning_reason",
        "current_level",
        "weekly_study_days",
        "daily_minutes_goal",
        "updated_at",
    )
    list_filter = ("learning_reason", "current_level")
    search_fields = ("user__email",)
    readonly_fields = ("created_at", "updated_at")


@admin.register(EmailVerificationOTP)
class EmailVerificationOTPAdmin(admin.ModelAdmin):
    list_display = ("email", "purpose", "verified_at", "consumed_at", "expires_at", "attempts")
    list_filter = ("purpose",)
    search_fields = ("email",)
    readonly_fields = ("created_at",)


@admin.register(TrustedDevice)
class TrustedDeviceAdmin(admin.ModelAdmin):
    list_display = (
        "user",
        "device_label",
        "auto_sign_in",
        "quick_sign_in",
        "last_used_at",
        "expires_at",
        "revoked_at",
    )
    list_filter = ("auto_sign_in", "quick_sign_in")
    search_fields = ("user__email", "device_label", "selector")
    readonly_fields = ("selector", "token_hash", "created_at", "last_used_at")
