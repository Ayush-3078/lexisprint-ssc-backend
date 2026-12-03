from __future__ import annotations

from django.conf import settings
from django.contrib.postgres.fields import ArrayField
from django.contrib.postgres.indexes import GinIndex
from django.core.exceptions import ValidationError
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.db.models import Q
from django.db.models.functions import Lower

from vocab.utils import build_search_text


class VocabItem(models.Model):
    """Core vocabulary or idiom entry aligned to SSC CGL exam patterns."""

    class ItemType(models.TextChoices):
        SYNONYM = "synonym", "Synonym"
        ANTONYM = "antonym", "Antonym"
        IDIOM = "idiom", "Idiom & Phrase"
        OWS = "ows", "One-Word Substitution"
        CONFUSED = "confused", "Commonly Confused"
        SPELLING = "spelling", "Spelling"

    class ContentSource(models.TextChoices):
        CURATED = "curated", "Curated"
        LLM_PROMOTED = "llm_promoted", "LLM Promoted"
        USER_CUSTOM = "user_custom", "User Custom"

    class AiExamRelevance(models.TextChoices):
        UNASSESSED = "unassessed", "Unassessed"
        HIGH = "high", "High"
        MEDIUM = "medium", "Medium"
        LOW = "low", "Low"

    item_type = models.CharField(max_length=20, choices=ItemType.choices)
    headword = models.CharField(max_length=255)
    slug = models.SlugField(max_length=255, unique=True)
    phonetic = models.CharField(max_length=120, blank=True, default="")
    part_of_speech = models.CharField(max_length=40, blank=True, default="")
    meaning = models.TextField()
    simple_explanation = models.TextField(blank=True, default="")
    hindi_gloss = models.CharField(max_length=255, blank=True, default="")
    synonyms = ArrayField(
        models.CharField(max_length=120),
        blank=True,
        default=list,
    )
    antonyms = ArrayField(
        models.CharField(max_length=120),
        blank=True,
        default=list,
    )
    example_sentence = models.TextField(blank=True, default="")
    example_sentences = ArrayField(
        models.TextField(),
        blank=True,
        default=list,
    )
    mnemonic = models.TextField(blank=True, default="")
    usage_note = models.TextField(blank=True, default="")
    emoji = models.CharField(max_length=16, blank=True, default="")
    trap_notes = models.JSONField(blank=True, default=dict)
    difficulty = models.PositiveSmallIntegerField(
        default=2,
        validators=[MinValueValidator(1), MaxValueValidator(5)],
    )
    frequency_score = models.PositiveIntegerField(default=50)
    cluster_slug = models.SlugField(max_length=120, blank=True, default="")
    search_text = models.TextField(blank=True, default="")
    content_source = models.CharField(
        max_length=20,
        choices=ContentSource.choices,
        default=ContentSource.CURATED,
        db_index=True,
    )
    ai_exam_relevance = models.CharField(
        max_length=20,
        choices=AiExamRelevance.choices,
        default=AiExamRelevance.UNASSESSED,
    )
    ai_relevance_note = models.CharField(max_length=240, blank=True, default="")
    owner_verified = models.BooleanField(default=True, db_index=True)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            GinIndex(
                fields=["headword"],
                name="idx_vocab_headword_trgm",
                opclasses=["gin_trgm_ops"],
            ),
            GinIndex(
                fields=["meaning"],
                name="idx_vocab_meaning_trgm",
                opclasses=["gin_trgm_ops"],
            ),
            GinIndex(
                fields=["search_text"],
                name="idx_vocab_search_text_trgm",
                opclasses=["gin_trgm_ops"],
            ),
            models.Index(fields=["item_type"], name="idx_vocab_item_type"),
            models.Index(fields=["difficulty"], name="idx_vocab_difficulty"),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(difficulty__gte=1, difficulty__lte=5),
                name="chk_vocab_difficulty_1_5",
            ),
            models.CheckConstraint(
                condition=Q(example_sentences__len__lte=4),
                name="chk_vocab_example_sentences_max_4",
            ),
        ]
        ordering = ["headword"]

    def clean(self) -> None:
        super().clean()
        syn_set = {s.strip().lower() for s in (self.synonyms or []) if s.strip()}
        ant_set = {a.strip().lower() for a in (self.antonyms or []) if a.strip()}
        overlap = syn_set & ant_set
        if overlap:
            raise ValidationError(
                {"antonyms": f"Terms cannot appear in both synonyms and antonyms: {sorted(overlap)}"}
            )
        if self.example_sentences and len(self.example_sentences) > 4:
            raise ValidationError(
                {"example_sentences": "At most 4 example sentences are allowed."}
            )
        if self.emoji and len(self.emoji.strip()) > 4:
            raise ValidationError({"emoji": "Emoji cue must be at most 4 characters."})

    def save(self, *args, **kwargs) -> None:
        self.search_text = build_search_text(
            headword=self.headword,
            meaning=self.meaning,
            hindi_gloss=self.hindi_gloss,
            synonyms=self.synonyms,
            antonyms=self.antonyms,
        )
        update_fields = kwargs.get("update_fields")
        if update_fields is not None:
            uf = set(update_fields)
            if uf & {"headword", "meaning", "hindi_gloss", "synonyms", "antonyms"}:
                uf.add("search_text")
                kwargs["update_fields"] = list(uf)
        super().save(*args, **kwargs)

    def __str__(self) -> str:
        return f"{self.headword} ({self.item_type})"


def learner_visible_vocab_q(prefix: str = "") -> Q:
    """Return Q excluding unverified llm_promoted items when LLM_HIDE_UNVERIFIED_FROM_LEARNERS=True."""
    if not getattr(settings, "LLM_HIDE_UNVERIFIED_FROM_LEARNERS", False):
        return Q()
    return ~Q(
        **{
            f"{prefix}content_source": VocabItem.ContentSource.LLM_PROMOTED,
            f"{prefix}owner_verified": False,
        }
    )


def is_item_visible_to_learners(item: VocabItem) -> bool:
    """Return True if item may be served in learner study, quiz, and practice pools."""
    if not item.is_active:
        return False
    if getattr(settings, "LLM_HIDE_UNVERIFIED_FROM_LEARNERS", False):
        if (
            item.content_source == VocabItem.ContentSource.LLM_PROMOTED
            and not item.owner_verified
        ):
            return False
    return True


class ItemPyqTag(models.Model):
    """Previous-Year Question tag linking a VocabItem to an SSC exam/year/tier/shift."""

    item = models.ForeignKey(
        VocabItem,
        on_delete=models.CASCADE,
        related_name="pyq_tags",
    )
    exam = models.CharField(max_length=60, default="SSC CGL")
    year = models.PositiveSmallIntegerField(
        validators=[MinValueValidator(2000), MaxValueValidator(2100)],
    )
    tier = models.CharField(max_length=20)
    shift = models.CharField(max_length=80, blank=True, default="")
    asked_as = models.CharField(max_length=30, blank=True, default="")

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["item", "exam", "year", "tier", "shift"],
                name="uq_vocab_pyq_tag",
            ),
            models.CheckConstraint(
                condition=Q(year__gte=2000, year__lte=2100),
                name="chk_vocab_pyq_year_range",
            ),
        ]
        indexes = [
            models.Index(fields=["year", "tier"], name="idx_vocab_pyq_year_tier"),
        ]

    def __str__(self) -> str:
        parts = [self.exam, str(self.year), self.tier]
        if self.shift:
            parts.append(self.shift)
        return " ".join(parts)


class WordList(models.Model):
    """User-curated personal vocabulary list / collection."""

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="word_lists",
    )
    name = models.CharField(max_length=80)
    description = models.CharField(max_length=240, blank=True, default="")
    items = models.ManyToManyField(VocabItem, related_name="word_lists", blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["name", "id"]
        constraints = [
            models.UniqueConstraint(
                "user",
                Lower("name"),
                name="uq_vocab_wordlist_user_name_ci",
            ),
        ]

    def __str__(self) -> str:
        return f"{self.user.email} | {self.name}"
