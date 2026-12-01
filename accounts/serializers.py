from rest_framework import serializers

from accounts.models import User, UserPreference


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


class UserProfileSerializer(serializers.ModelSerializer):
    preferences = UserPreferenceSerializer(source="preference", read_only=True)
    display_name = serializers.SerializerMethodField()

    class Meta:
        model = User
        fields = ["id", "email", "name", "display_name", "xp_total", "preferences"]

    def get_display_name(self, obj: User) -> str:
        return obj.get_display_name()


class RegisterSerializer(serializers.Serializer):
    email = serializers.EmailField(max_length=254)
    password = serializers.CharField(write_only=True, min_length=1)
    name = serializers.CharField(max_length=150, required=False, allow_blank=True, default="")


class LoginSerializer(serializers.Serializer):
    email = serializers.EmailField(max_length=254)
    password = serializers.CharField(write_only=True, min_length=1)
