from __future__ import annotations

from rest_framework import serializers

from vocab.models import VocabItem


class VocabItemCreateSerializer(serializers.Serializer):
    item_type = serializers.ChoiceField(choices=VocabItem.ItemType.choices)
    headword = serializers.CharField(max_length=255, trim_whitespace=True)
    part_of_speech = serializers.CharField(
        max_length=40, required=False, allow_blank=True, default=""
    )
    meaning = serializers.CharField(min_length=5, trim_whitespace=True)
    simple_explanation = serializers.CharField(
        required=False, allow_blank=True, default=""
    )
    hindi_gloss = serializers.CharField(
        max_length=255, required=False, allow_blank=True, default=""
    )
    synonyms = serializers.ListField(
        child=serializers.CharField(max_length=120, trim_whitespace=True),
        required=False,
        default=list,
    )
    antonyms = serializers.ListField(
        child=serializers.CharField(max_length=120, trim_whitespace=True),
        required=False,
        default=list,
    )
    example_sentences = serializers.ListField(
        child=serializers.CharField(trim_whitespace=True),
        required=False,
        default=list,
        max_length=4,
    )
    mnemonic = serializers.CharField(required=False, allow_blank=True, default="")
    usage_note = serializers.CharField(required=False, allow_blank=True, default="")
    emoji = serializers.CharField(
        max_length=16, required=False, allow_blank=True, default=""
    )
    difficulty = serializers.IntegerField(min_value=1, max_value=5, required=False, default=2)

    @staticmethod
    def _clean_list(values: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for raw in values:
            cleaned = raw.strip()
            if not cleaned:
                continue
            low = cleaned.lower()
            if low in seen:
                continue
            seen.add(low)
            out.append(cleaned)
        return out

    def validate(self, attrs: dict) -> dict:
        synonyms = self._clean_list(attrs.get("synonyms", []))
        antonyms = self._clean_list(attrs.get("antonyms", []))
        overlap = {s.lower() for s in synonyms} & {a.lower() for a in antonyms}
        if overlap:
            raise serializers.ValidationError(
                {
                    "antonyms": [
                        f"Terms cannot appear in both synonyms and antonyms: {', '.join(sorted(overlap))}"
                    ]
                }
            )
        attrs["synonyms"] = synonyms
        attrs["antonyms"] = antonyms
        attrs["example_sentences"] = [
            s.strip() for s in attrs.get("example_sentences", []) if s.strip()
        ][:4]
        return attrs


class WordListCreateSerializer(serializers.Serializer):
    name = serializers.CharField(max_length=80, trim_whitespace=True)
    description = serializers.CharField(
        max_length=240, required=False, allow_blank=True, default=""
    )


class WordListItemMutateSerializer(serializers.Serializer):
    item_id = serializers.IntegerField(min_value=1)
    action = serializers.ChoiceField(
        choices=["add", "remove", "toggle"],
        required=False,
        default="toggle",
    )
