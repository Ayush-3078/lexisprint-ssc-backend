from django.contrib import admin

from quizzes.models import QuizPreset, QuizQuestion, QuizSession


@admin.register(QuizPreset)
class QuizPresetAdmin(admin.ModelAdmin):
    list_display = (
        "code",
        "name",
        "question_count",
        "positive_mark",
        "negative_mark",
        "seconds_per_question",
        "is_active",
    )
    list_filter = ("is_active",)


class QuizQuestionInline(admin.TabularInline):
    model = QuizQuestion
    extra = 0
    readonly_fields = (
        "position",
        "item",
        "question_type",
        "prompt",
        "options",
        "correct_index",
        "selected_index",
        "is_correct",
        "time_spent_ms",
    )
    can_delete = False


@admin.register(QuizSession)
class QuizSessionAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "user",
        "preset_code",
        "mode",
        "status",
        "score",
        "max_score",
        "started_at",
    )
    list_filter = ("status", "mode", "preset_code")
    search_fields = ("user__email",)
    readonly_fields = (
        "user",
        "preset",
        "preset_code",
        "preset_name",
        "positive_mark",
        "negative_mark",
        "seconds_per_question",
        "question_count",
        "started_at",
        "deadline_at",
        "finished_at",
        "score",
        "max_score",
        "correct_count",
        "wrong_count",
        "skipped_count",
        "total_time_ms",
        "requeued_count",
    )
    inlines = [QuizQuestionInline]

    def has_add_permission(self, request) -> bool:
        return False
