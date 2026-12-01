from django.contrib import admin

from vocab.models import ItemPyqTag, VocabItem


class ItemPyqTagInline(admin.TabularInline):
    model = ItemPyqTag
    extra = 1
    fields = ("exam", "year", "tier", "shift", "asked_as")


@admin.action(description="Activate selected vocabulary items")
def activate_items(modeladmin, request, queryset) -> None:
    updated = queryset.update(is_active=True)
    modeladmin.message_user(request, f"Activated {updated} item(s).")


@admin.action(description="Deactivate selected vocabulary items")
def deactivate_items(modeladmin, request, queryset) -> None:
    updated = queryset.update(is_active=False)
    modeladmin.message_user(request, f"Deactivated {updated} item(s).")


@admin.register(VocabItem)
class VocabItemAdmin(admin.ModelAdmin):
    list_display = ("headword", "item_type", "difficulty", "is_active", "updated_at")
    search_fields = ("headword", "meaning", "hindi_gloss")
    list_filter = ("item_type", "difficulty", "is_active")
    inlines = [ItemPyqTagInline]
    readonly_fields = ("created_at", "updated_at")
    list_per_page = 50
    prepopulated_fields = {"slug": ("headword",)}
    actions = [activate_items, deactivate_items]


@admin.register(ItemPyqTag)
class ItemPyqTagAdmin(admin.ModelAdmin):
    list_display = ("item", "exam", "year", "tier", "shift", "asked_as")
    list_filter = ("exam", "year", "tier")
    search_fields = ("item__headword", "shift")
    list_per_page = 50
