from rest_framework import serializers

from practice.constants import (
    DEFAULT_BATCH_COUNT,
    MAX_BATCH_COUNT,
    VALID_NEXT_TRACKS,
)
from practice.models import PracticeQuestion


class PracticeNextSerializer(serializers.Serializer):
    track = serializers.ChoiceField(choices=VALID_NEXT_TRACKS)
    count = serializers.IntegerField(
        min_value=1,
        max_value=MAX_BATCH_COUNT,
        default=DEFAULT_BATCH_COUNT,
        required=False,
    )
    exclude_ids = serializers.ListField(
        child=serializers.IntegerField(min_value=1),
        required=False,
        default=list,
        max_length=100,
    )
    mistakes_only = serializers.BooleanField(required=False, default=False)
    variety = serializers.BooleanField(required=False, default=False)
    list_id = serializers.IntegerField(min_value=1, required=False, allow_null=True, default=None)


class PracticeAnswerSerializer(serializers.Serializer):
    question_id = serializers.IntegerField(min_value=1)
    selected_index = serializers.IntegerField(min_value=0, max_value=3, allow_null=True)
    time_ms = serializers.IntegerField(min_value=0, default=0, required=False)
    combo = serializers.IntegerField(min_value=0, default=0, required=False)


class PracticeQuestionPromptSerializer(serializers.ModelSerializer):
    """Strictly omits correct_index, is_correct, distractor_notes, and explanations."""

    item_id = serializers.IntegerField(source="item.id", read_only=True)
    emoji = serializers.CharField(source="item.emoji", read_only=True)
    in_mistake_bank = serializers.BooleanField(source="was_mistake_bank", read_only=True)

    class Meta:
        model = PracticeQuestion
        fields = [
            "id",
            "item_id",
            "track",
            "question_type",
            "prompt",
            "options",
            "emoji",
            "in_mistake_bank",
        ]
