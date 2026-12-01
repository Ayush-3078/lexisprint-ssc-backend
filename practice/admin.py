from django.contrib import admin

from practice.models import PracticeProgress, PracticeQuestion


@admin.register(PracticeProgress)
class PracticeProgressAdmin(admin.ModelAdmin):
    list_display = (
        "user",
        "item",
        "track",
        "mastery_level",
        "in_mistake_bank",
        "correct_streak",
        "attempts",
        "last_seen_at",
    )
    list_filter = ("track", "in_mistake_bank", "mastery_level")
    search_fields = ("user__email", "item__headword")


@admin.register(PracticeQuestion)
class PracticeQuestionAdmin(admin.ModelAdmin):
    list_display = ("id", "user", "track", "item", "is_correct", "xp_awarded", "created_at")
    list_filter = ("track", "question_type", "is_correct")
    search_fields = ("user__email", "item__headword")
