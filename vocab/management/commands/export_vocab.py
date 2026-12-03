from __future__ import annotations

import json
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from vocab.models import VocabItem


class Command(BaseCommand):
    help = "Export all VocabItem records and PYQ tags to canonical import_vocab JSON format."

    def add_arguments(self, parser) -> None:
        parser.add_argument("path", type=str, help="Destination JSON file path.")
        parser.add_argument(
            "--include-inactive",
            action="store_true",
            help="Include inactive VocabItem entries in the export.",
        )

    def handle(self, *args, **options) -> None:
        out_path = Path(options["path"])
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise CommandError(f"Could not create directory for '{out_path}': {exc}") from exc

        qs = VocabItem.objects.prefetch_related("pyq_tags").order_by("id")
        if not options["include_inactive"]:
            qs = qs.filter(is_active=True)

        exported_items = []
        for item in qs:
            exported_items.append(
                {
                    "item_type": item.item_type,
                    "headword": item.headword,
                    "part_of_speech": item.part_of_speech,
                    "phonetic": item.phonetic,
                    "meaning": item.meaning,
                    "simple_explanation": item.simple_explanation,
                    "hindi_gloss": item.hindi_gloss,
                    "synonyms": list(item.synonyms or []),
                    "antonyms": list(item.antonyms or []),
                    "example_sentence": item.example_sentence,
                    "example_sentences": list(item.example_sentences or []),
                    "mnemonic": item.mnemonic,
                    "usage_note": item.usage_note,
                    "emoji": item.emoji,
                    "difficulty": item.difficulty,
                    "frequency_score": item.frequency_score,
                    "content_source": item.content_source,
                    "ai_exam_relevance": item.ai_exam_relevance,
                    "ai_relevance_note": item.ai_relevance_note,
                    "pyq_tags": [
                        {
                            "exam": t.exam,
                            "year": t.year,
                            "tier": t.tier,
                            "shift": t.shift,
                            "asked_as": t.asked_as,
                        }
                        for t in item.pyq_tags.all().order_by("year", "tier", "id")
                    ],
                }
            )

        payload = {"items": exported_items}
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        self.stdout.write(f"[EXPORT] wrote {len(exported_items)} item(s) to {out_path}")
