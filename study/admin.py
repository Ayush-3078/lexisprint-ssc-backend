from django.contrib import admin

from study.models import ReviewLog, UserItemProgress


@admin.register(UserItemProgress)
class UserItemProgressAdmin(admin.ModelAdmin):
    list_display = (
        "user",
        "item",
        "state",
        "due",
        "stability",
        "reps",
        "lapses",
        "is_leech",
        "is_bookmarked",
    )
    list_filter = ("state", "is_leech", "is_bookmarked")
    search_fields = ("user__email", "item__headword")
    list_per_page = 50
    readonly_fields = (
        "user",
        "item",
        "fsrs_card_state",
        "card_id",
        "state",
        "step",
        "due",
        "stability",
        "difficulty",
        "last_review",
        "first_reviewed_at",
        "reps",
        "lapses",
        "elapsed_days",
        "scheduled_days",
        "avg_reaction_ms",
        "created_at",
        "updated_at",
    )

    def has_add_permission(self, request) -> bool:
        return False


@admin.register(ReviewLog)
class ReviewLogAdmin(admin.ModelAdmin):
    list_display = (
        "user",
        "item",
        "rating",
        "reaction_ms",
        "state_before",
        "state_after",
        "scheduled_days",
        "source",
        "reviewed_at",
    )
    list_filter = ("rating", "source", "state_after")
    search_fields = ("user__email", "item__headword")
    list_per_page = 50
    readonly_fields = (
        "user",
        "item",
        "rating",
        "reaction_ms",
        "state_before",
        "state_after",
        "stability_before",
        "stability_after",
        "scheduled_days",
        "speed_gate_applied",
        "source",
        "reviewed_at",
    )

    def has_add_permission(self, request) -> bool:
        return False

    def has_change_permission(self, request, obj=None) -> bool:
        return False
