import json
from pathlib import Path

import pytest
from django.core.management import call_command

from vocab.models import VocabItem


@pytest.mark.django_db
class TestExportVocabCommand:
    def test_export_then_import_roundtrip_into_empty_db(self, tmp_path: Path):
        sample_path = Path(__file__).resolve().parent.parent / "data" / "curated" / "sample_20.json"
        ows_path = Path(__file__).resolve().parent.parent / "data" / "curated" / "sample_ows_6.json"
        call_command("import_vocab", str(sample_path))
        call_command("import_vocab", str(ows_path))
        assert VocabItem.objects.count() == 26

        # Add PYQ tag and rich content fields to verify full round-trip
        obdurate = VocabItem.objects.get(slug="obdurate-synonym")
        obdurate.simple_explanation = "Refusing to bend even when others ask nicely."
        obdurate.usage_note = "Commonly paired with officials or attitudes."
        obdurate.emoji = "🪨"
        obdurate.content_source = VocabItem.ContentSource.LLM_PROMOTED
        obdurate.ai_exam_relevance = VocabItem.AiExamRelevance.HIGH
        obdurate.ai_relevance_note = "Commonly tested formal adjective."
        obdurate.example_sentences = [
            "The obdurate manager refused to budge.",
            "Obdurate resistance delayed the plan.",
        ]
        obdurate.example_sentence = obdurate.example_sentences[0]
        obdurate.save()
        obdurate.pyq_tags.create(
            exam="SSC CGL",
            year=2023,
            tier="Tier-2",
            shift="02 Mar Shift-1",
            asked_as="antonym",
        )

        export_path = tmp_path / "exported.json"
        call_command("export_vocab", str(export_path))
        exported_data = json.loads(export_path.read_text(encoding="utf-8"))
        assert len(exported_data["items"]) == 26

        def _snap():
            return [
                (
                    it.slug,
                    it.item_type,
                    it.headword,
                    it.part_of_speech,
                    it.meaning,
                    it.simple_explanation,
                    it.hindi_gloss,
                    list(it.synonyms),
                    list(it.antonyms),
                    it.example_sentence,
                    list(it.example_sentences),
                    it.mnemonic,
                    it.usage_note,
                    it.emoji,
                    it.difficulty,
                    it.frequency_score,
                    it.content_source,
                    it.ai_exam_relevance,
                    it.ai_relevance_note,
                    [
                        (t.exam, t.year, t.tier, t.shift, t.asked_as)
                        for t in it.pyq_tags.all().order_by("year", "tier")
                    ],
                )
                for it in VocabItem.objects.prefetch_related("pyq_tags").order_by("slug")
            ]

        snapshot_before = _snap()

        VocabItem.objects.all().delete()
        assert VocabItem.objects.count() == 0

        call_command("import_vocab", str(export_path))
        assert VocabItem.objects.count() == 26
        assert _snap() == snapshot_before
