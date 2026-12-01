import json
from pathlib import Path

import pytest
from django.core.management import call_command

from vocab.models import VocabItem


@pytest.mark.django_db
class TestExportVocabCommand:
    def test_export_then_import_roundtrip_into_empty_db(self, tmp_path: Path):
        sample_path = Path(__file__).resolve().parent.parent / "data" / "curated" / "sample_20.json"
        call_command("import_vocab", str(sample_path))
        assert VocabItem.objects.count() == 20

        # Add PYQ tag to verify tags also round-trip cleanly
        obdurate = VocabItem.objects.get(slug="obdurate-synonym")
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
        assert len(exported_data["items"]) == 20

        snapshot_before = [
            (
                it.slug,
                it.item_type,
                it.headword,
                it.meaning,
                it.hindi_gloss,
                list(it.synonyms),
                list(it.antonyms),
                it.example_sentence,
                it.mnemonic,
                it.difficulty,
                [(t.exam, t.year, t.tier, t.shift, t.asked_as) for t in it.pyq_tags.all().order_by("year", "tier")],
            )
            for it in VocabItem.objects.prefetch_related("pyq_tags").order_by("slug")
        ]

        # Clear table (simulate empty DB) and re-import exported JSON
        VocabItem.objects.all().delete()
        assert VocabItem.objects.count() == 0

        call_command("import_vocab", str(export_path))
        assert VocabItem.objects.count() == 20

        snapshot_after = [
            (
                it.slug,
                it.item_type,
                it.headword,
                it.meaning,
                it.hindi_gloss,
                list(it.synonyms),
                list(it.antonyms),
                it.example_sentence,
                it.mnemonic,
                it.difficulty,
                [(t.exam, t.year, t.tier, t.shift, t.asked_as) for t in it.pyq_tags.all().order_by("year", "tier")],
            )
            for it in VocabItem.objects.prefetch_related("pyq_tags").order_by("slug")
        ]
        assert snapshot_after == snapshot_before
