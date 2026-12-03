from django import forms
from django.contrib import admin
from django.contrib import messages
from django.core.exceptions import ValidationError

from vocab.models import ItemPyqTag, VocabItem
from vocab.services.importer import sentence_contains_headword


class VocabItemAdminForm(forms.ModelForm):
    class Meta:
        model = VocabItem
        fields = "__all__"

    def clean(self):
        cleaned = super().clean()
        headword = (cleaned.get("headword") or "").strip()
        item_type = cleaned.get("item_type")
        example_sentence = (cleaned.get("example_sentence") or "").strip()
        example_sentences = [
            s.strip() for s in (cleaned.get("example_sentences") or []) if s and s.strip()
        ]
        emoji = (cleaned.get("emoji") or "").strip()

        if len(emoji) > 4:
            self.add_error("emoji", "Emoji cue must be at most 4 characters.")

        if example_sentences:
            cleaned["example_sentence"] = example_sentences[0]
        elif example_sentence:
            example_sentences = [example_sentence]
        cleaned["example_sentences"] = example_sentences

        if len(example_sentences) > 4:
            self.add_error("example_sentences", "At most 4 example sentences are allowed.")

        if headword:
            for sent in example_sentences:
                if not sentence_contains_headword(sent, headword):
                    if item_type == VocabItem.ItemType.IDIOM:
                        self._idiom_sentence_warning = sent
                    else:
                        raise ValidationError(
                            {
                                "example_sentences": (
                                    f"Example sentence must contain '{headword}': {sent}"
                                )
                            }
                        )
        cleaned["emoji"] = emoji
        return cleaned


class ItemPyqTagInline(admin.TabularInline):
    model = ItemPyqTag
    extra = 1
    fields = ("exam", "year", "tier", "shift", "asked_as")


class NeedsOwnerVerificationFilter(admin.SimpleListFilter):
    title = "owner verification"
    parameter_name = "needs_owner_verification"

    def lookups(self, request, model_admin):
        return (
            ("needs_verification", "Needs owner verification (LLM promoted & unverified)"),
            ("verified", "Owner verified"),
        )

    def queryset(self, request, queryset):
        val = self.value()
        if val == "needs_verification":
            return queryset.filter(
                content_source=VocabItem.ContentSource.LLM_PROMOTED,
                owner_verified=False,
            )
        if val == "verified":
            return queryset.filter(owner_verified=True)
        return queryset


@admin.action(description="Activate selected vocabulary items")
def activate_items(modeladmin, request, queryset) -> None:
    updated = queryset.update(is_active=True)
    modeladmin.message_user(request, f"Activated {updated} item(s).")


@admin.action(description="Deactivate selected vocabulary items")
def deactivate_items(modeladmin, request, queryset) -> None:
    updated = queryset.update(is_active=False)
    modeladmin.message_user(request, f"Deactivated {updated} item(s).")


@admin.action(description="Mark selected items owner-verified")
def mark_verified(modeladmin, request, queryset) -> None:
    updated = queryset.update(owner_verified=True)
    modeladmin.message_user(request, f"Marked {updated} item(s) as owner_verified.")


@admin.register(VocabItem)
class VocabItemAdmin(admin.ModelAdmin):
    form = VocabItemAdminForm
    list_display = (
        "headword",
        "emoji",
        "item_type",
        "content_source",
        "owner_verified",
        "difficulty",
        "is_active",
        "updated_at",
    )
    search_fields = ("headword", "meaning", "simple_explanation", "hindi_gloss", "usage_note")
    list_filter = (
        "item_type",
        "content_source",
        "owner_verified",
        NeedsOwnerVerificationFilter,
        "difficulty",
        "is_active",
        "pyq_tags__year",
    )
    inlines = [ItemPyqTagInline]
    readonly_fields = ("created_at", "updated_at")
    list_per_page = 50
    prepopulated_fields = {"slug": ("headword",)}
    actions = [activate_items, deactivate_items, mark_verified]

    def save_model(self, request, obj, form, change):
        super().save_model(request, obj, form, change)
        warn_sent = getattr(form, "_idiom_sentence_warning", None)
        if warn_sent:
            messages.warning(
                request,
                f"Saved '{obj.headword}', though idiom example does not literally contain the phrase: {warn_sent}",
            )


@admin.register(ItemPyqTag)
class ItemPyqTagAdmin(admin.ModelAdmin):
    list_display = ("item", "exam", "year", "tier", "shift", "asked_as")
    list_filter = ("exam", "year", "tier")
    search_fields = ("item__headword", "shift")
    list_per_page = 50
