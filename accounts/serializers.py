from rest_framework import serializers

from accounts.models import DEFAULT_FOCUS_TRACKS, LearnerProfile, User, UserPreference


class UserPreferenceSerializer(serializers.ModelSerializer):
    daily_new_limit = serializers.IntegerField(min_value=5, max_value=50)
    daily_review_limit = serializers.IntegerField(min_value=10, max_value=500)
    desired_retention = serializers.FloatField(min_value=0.80, max_value=0.97)
    daily_goal_xp = serializers.IntegerField(min_value=20, max_value=200)

    class Meta:
        model = UserPreference
        fields = [
            "target_exam",
            "daily_new_limit",
            "daily_review_limit",
            "desired_retention",
            "daily_goal_xp",
            "dark_mode",
            "onboarding_completed",
            "created_at",
            "updated_at",
        ]
        read_only_fields = ["created_at", "updated_at"]


class LearnerProfileSerializer(serializers.ModelSerializer):
    focus_tracks = serializers.ListField(
        child=serializers.ChoiceField(choices=DEFAULT_FOCUS_TRACKS),
        min_length=1,
        max_length=4,
        required=False,
    )
    weekly_study_days = serializers.IntegerField(min_value=1, max_value=7, required=False)
    daily_minutes_goal = serializers.IntegerField(min_value=5, max_value=120, required=False)

    class Meta:
        model = LearnerProfile
        fields = [
            "learning_reason",
            "current_level",
            "focus_tracks",
            "known_topics_note",
            "learning_goals_note",
            "weekly_study_days",
            "daily_minutes_goal",
            "created_at",
            "updated_at",
        ]
        read_only_fields = ["created_at", "updated_at"]

    def validate_focus_tracks(self, value: list[str]) -> list[str]:
        deduped = list(dict.fromkeys(value))
        if not deduped:
            raise serializers.ValidationError("Select at least one focus area.")
        return deduped

    def to_representation(self, instance: LearnerProfile) -> dict:
        data = super().to_representation(instance)
        data["focus_tracks"] = instance.get_focus_tracks()
        return data


class ProfileUpdateSerializer(serializers.Serializer):
    first_name = serializers.CharField(max_length=75, required=False, allow_blank=True)
    last_name = serializers.CharField(max_length=75, required=False, allow_blank=True)
    name = serializers.CharField(max_length=150, required=False, allow_blank=True)
    display_name = serializers.CharField(max_length=150, required=False, allow_blank=True)
    learning_reason = serializers.ChoiceField(
        choices=LearnerProfile.LearningReason.choices,
        required=False,
    )
    current_level = serializers.ChoiceField(
        choices=LearnerProfile.CurrentLevel.choices,
        required=False,
    )
    focus_tracks = serializers.ListField(
        child=serializers.ChoiceField(choices=DEFAULT_FOCUS_TRACKS),
        min_length=1,
        max_length=4,
        required=False,
    )
    known_topics_note = serializers.CharField(max_length=400, required=False, allow_blank=True)
    learning_goals_note = serializers.CharField(max_length=400, required=False, allow_blank=True)
    weekly_study_days = serializers.IntegerField(min_value=1, max_value=7, required=False)
    daily_minutes_goal = serializers.IntegerField(min_value=5, max_value=120, required=False)

    def validate_focus_tracks(self, value: list[str]) -> list[str]:
        deduped = list(dict.fromkeys(value))
        if not deduped:
            raise serializers.ValidationError("Select at least one focus area.")
        return deduped


class UserProfileSerializer(serializers.ModelSerializer):
    preferences = UserPreferenceSerializer(source="preference", read_only=True)
    profile = serializers.SerializerMethodField()
    display_name = serializers.SerializerMethodField()

    class Meta:
        model = User
        fields = [
            "id",
            "email",
            "email_verified",
            "first_name",
            "last_name",
            "name",
            "display_name",
            "xp_total",
            "date_joined",
            "preferences",
            "profile",
        ]

    def get_display_name(self, obj: User) -> str:
        return obj.get_display_name()

    def get_profile(self, obj: User) -> dict:
        prof, _ = LearnerProfile.objects.get_or_create(
            user=obj,
            defaults={"focus_tracks": list(DEFAULT_FOCUS_TRACKS)},
        )
        return LearnerProfileSerializer(prof).data


class RegisterSerializer(serializers.Serializer):
    email = serializers.EmailField(max_length=254)
    password = serializers.CharField(write_only=True, min_length=1)
    name = serializers.CharField(max_length=150, required=False, allow_blank=True, default="")


class RequestOTPSerializer(serializers.Serializer):
    email = serializers.EmailField(max_length=254)
    first_name = serializers.CharField(
        max_length=75,
        trim_whitespace=True,
        error_messages={
            "required": "First name is required.",
            "blank": "First name is required.",
        },
    )
    last_name = serializers.CharField(
        max_length=75,
        trim_whitespace=True,
        error_messages={
            "required": "Surname is required.",
            "blank": "Surname is required.",
        },
    )


class VerifyOTPSerializer(serializers.Serializer):
    email = serializers.EmailField(max_length=254)
    otp = serializers.RegexField(
        regex=r"^\d{6}$",
        error_messages={"invalid": "Enter the 6-digit verification code."},
    )


class CompleteOTPRegisterSerializer(serializers.Serializer):
    email = serializers.EmailField(max_length=254)
    verification_token = serializers.CharField(min_length=16, max_length=128)
    password = serializers.CharField(write_only=True, min_length=1)
    confirm_password = serializers.CharField(write_only=True, min_length=1)
    first_name = serializers.CharField(max_length=75, required=False, allow_blank=True, default="")
    last_name = serializers.CharField(max_length=75, required=False, allow_blank=True, default="")
    name = serializers.CharField(max_length=150, required=False, allow_blank=True, default="")


class LoginSerializer(serializers.Serializer):
    email = serializers.EmailField(max_length=254)
    password = serializers.CharField(write_only=True, min_length=1)
    remember_me = serializers.BooleanField(required=False, default=True)
    save_member_details = serializers.BooleanField(required=False, allow_null=True, default=None)


class DeviceLoginSerializer(serializers.Serializer):
    keep_signed_in = serializers.BooleanField(required=False, default=True)


class DeviceRememberSerializer(serializers.Serializer):
    keep_signed_in = serializers.BooleanField(required=True)
    save_member_details = serializers.BooleanField(required=False, default=True)


class LogoutSerializer(serializers.Serializer):
    forget_device = serializers.BooleanField(required=False, default=False)
