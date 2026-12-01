from rest_framework import serializers

from quizzes.models import QuizPreset, QuizQuestion, QuizSession


class QuizPresetSerializer(serializers.ModelSerializer):
    class Meta:
        model = QuizPreset
        fields = [
            "code",
            "name",
            "description",
            "question_count",
            "positive_mark",
            "negative_mark",
            "seconds_per_question",
            "allowed_item_types",
        ]


class QuizStartSerializer(serializers.Serializer):
    preset_code = serializers.SlugField(max_length=40)
    mode = serializers.ChoiceField(choices=QuizSession.Mode.choices, default=QuizSession.Mode.MIXED)
    question_count = serializers.IntegerField(min_value=1, max_value=50, required=False)
    seconds_per_question = serializers.IntegerField(min_value=5, max_value=120, required=False)


class QuizAnswerSerializer(serializers.Serializer):
    question_id = serializers.IntegerField(min_value=1)
    selected_index = serializers.IntegerField(min_value=0, max_value=3, allow_null=True)
    time_spent_ms = serializers.IntegerField(min_value=0, default=0)


class InProgressQuestionSerializer(serializers.ModelSerializer):
    """Strictly omits correct_index, is_correct, explanation, and distractor_notes."""

    class Meta:
        model = QuizQuestion
        fields = [
            "id",
            "position",
            "question_type",
            "prompt",
            "options",
            "selected_index",
            "time_spent_ms",
        ]


class ReviewQuestionSerializer(serializers.ModelSerializer):
    item_id = serializers.IntegerField(source="item.id", read_only=True)
    headword = serializers.CharField(source="item.headword", read_only=True)

    class Meta:
        model = QuizQuestion
        fields = [
            "id",
            "position",
            "item_id",
            "headword",
            "question_type",
            "prompt",
            "options",
            "correct_index",
            "selected_index",
            "is_correct",
            "time_spent_ms",
            "explanation",
            "distractor_notes",
        ]


class QuizSessionSummarySerializer(serializers.ModelSerializer):
    accuracy = serializers.SerializerMethodField()

    class Meta:
        model = QuizSession
        fields = [
            "id",
            "preset_code",
            "preset_name",
            "mode",
            "status",
            "question_count",
            "positive_mark",
            "negative_mark",
            "seconds_per_question",
            "score",
            "max_score",
            "correct_count",
            "wrong_count",
            "skipped_count",
            "accuracy",
            "total_time_ms",
            "requeued_count",
            "started_at",
            "deadline_at",
            "finished_at",
        ]

    def get_accuracy(self, obj: QuizSession) -> float:
        if obj.question_count <= 0:
            return 0.0
        return round((obj.correct_count / obj.question_count) * 100, 1)
