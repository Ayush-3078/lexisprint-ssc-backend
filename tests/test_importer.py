import json
from io import StringIO

import pytest
from django.core.management import CommandError, call_command

from vocab.models import VocabItem


@pytest.mark.django_db
class TestImportVocabCommand:
    def test_dry_run_writes_nothing_and_real_import_is_idempotent(self, tmp_path):
        payload = [
            {
                "item_type": "synonym",
                "headword": "Candid",
                "meaning": "Truthful and straightforward in speech.",
                "hindi_gloss": "स्पष्टवादी",
                "synonyms": ["frank", "forthright"],
                "antonyms": ["evasive", "deceitful"],
                "example_sentence": "She offered a candid opinion on the proposal.",
                "mnemonic": "Candid camera shows the honest truth.",
                "difficulty": 2,
                "pyq_tags": [
                    {"exam": "SSC CGL", "year": 2023, "tier": "Tier-1", "shift": "14 Jul S1"}
                ],
            },
            {
                "item_type": "idiom",
                "headword": "Break the ice",
                "meaning": "To initiate conversation and ease social tension.",
                "synonyms": [],
                "antonyms": [],
                "example_sentence": "A joke helped break the ice at the meeting.",
                "difficulty": 1,
            },
        ]
        path = tmp_path / "vocab.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        out_dry = StringIO()
        call_command("import_vocab", str(path), dry_run=True, stdout=out_dry)
        assert "[DRY RUN] created=2 updated=0 unchanged=0 rejected=0" in out_dry.getvalue()
        assert VocabItem.objects.count() == 0

        out_real = StringIO()
        call_command("import_vocab", str(path), stdout=out_real)
        assert "[IMPORT] created=2 updated=0 unchanged=0 rejected=0" in out_real.getvalue()
        assert VocabItem.objects.count() == 2

        out_second = StringIO()
        call_command("import_vocab", str(path), stdout=out_second)
        assert "[IMPORT] created=0 updated=0 unchanged=2 rejected=0" in out_second.getvalue()
        assert VocabItem.objects.count() == 2

        # Modify one field and verify updated=1, unchanged=1
        payload[0]["difficulty"] = 3
        path.write_text(json.dumps(payload), encoding="utf-8")
        out_third = StringIO()
        call_command("import_vocab", str(path), stdout=out_third)
        assert "[IMPORT] created=0 updated=1 unchanged=1 rejected=0" in out_third.getvalue()

    def test_validation_rejections_and_strict_mode(self, tmp_path):
        bad_rows = [
            {
                "item_type": "synonym",
                "headword": "Lucid",
                "meaning": "Clear and easy to understand.",
                "synonyms": ["lucid", "clear"],
                "antonyms": ["vague"],
                "example_sentence": "A lucid explanation.",
                "difficulty": 1,
            },
            {
                "item_type": "synonym",
                "headword": "Frugal",
                "meaning": "Economical with money or food.",
                "synonyms": ["thrifty", "careful"],
                "antonyms": ["thrifty", "lavish"],
                "example_sentence": "He leads a frugal life.",
                "difficulty": 2,
            },
            {
                "item_type": "synonym",
                "headword": "Brief",
                "meaning": "Short in duration.",
                "synonyms": ["concise"],
                "antonyms": ["lengthy"],
                "example_sentence": "Keep it brief.",
                "difficulty": 6,
            },
            {
                "item_type": "invalid_type",
                "headword": "Test",
                "meaning": "Valid length meaning.",
                "synonyms": [],
                "antonyms": [],
                "example_sentence": "Test sentence.",
                "difficulty": 2,
            },
            {
                "item_type": "synonym",
                "headword": "Calm",
                "meaning": "Peaceful and free from agitation.",
                "synonyms": ["serene", "Serene"],
                "antonyms": ["agitated"],
                "example_sentence": "Stay calm under pressure.",
                "difficulty": 2,
            },
            {
                "item_type": "synonym",
                "headword": "ValidWord",
                "meaning": "Legally or logically sound.",
                "synonyms": ["sound"],
                "antonyms": ["invalid"],
                "example_sentence": "ValidWord is a sound argument.",
                "difficulty": 2,
            },
        ]
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(bad_rows), encoding="utf-8")

        # Strict mode aborts all writes
        with pytest.raises(CommandError):
            call_command("import_vocab", str(path), strict=True, stdout=StringIO(), stderr=StringIO())
        assert VocabItem.objects.count() == 0

        # Non-strict imports only the 1 valid row and reports 5 rejections
        out = StringIO()
        err = StringIO()
        call_command("import_vocab", str(path), stdout=out, stderr=err)
        assert "[IMPORT] created=1 updated=0 unchanged=0 rejected=5" in out.getvalue()
        assert "Row 1" in err.getvalue()
        assert "Row 2" in err.getvalue()
        assert "Row 3" in err.getvalue()
        assert "Row 4" in err.getvalue()
        assert "Row 5" in err.getvalue()
        assert VocabItem.objects.filter(slug="validword-synonym").exists()

    def test_csv_import_works(self, tmp_path):
        csv_content = (
            "item_type,headword,meaning,hindi_gloss,synonyms,antonyms,example_sentence,mnemonic,difficulty,pyq_tags\n"
            'antonym,Audacious,"Showing bold willingness to take risks.",साहसी,daring|bold,timid|meek,"An audacious plan.",Bold nerve,2,"[{""exam"":""SSC CGL"",""year"":2023,""tier"":""Tier-2"",""shift"":""""}]"\n'
            'idiom,Cut corners,"Do something poorly to save time or money.",,,"",Never cut corners on tests.,Shortcut,1,\n'
        )
        csv_path = tmp_path / "sample.csv"
        csv_path.write_text(csv_content, encoding="utf-8")

        out = StringIO()
        call_command("import_vocab", str(csv_path), format="csv", stdout=out)
        assert "[IMPORT] created=2 updated=0 unchanged=0 rejected=0" in out.getvalue()
        item = VocabItem.objects.get(slug="audacious-antonym")
        assert item.synonyms == ["daring", "bold"]
        assert item.pyq_tags.count() == 1

    def test_rich_content_validation_inflections_emoji_and_idiom_warning(self, tmp_path):
        items = [
            {
                "item_type": "synonym",
                "headword": "Emit",
                "meaning": "Produce and discharge gas or light.",
                "simple_explanation": "Send out light or gas into the air.",
                "synonyms": ["release"],
                "antonyms": ["absorb"],
                "example_sentences": [
                    "Factories stopped emitting dark smoke.",
                    "Lamps emit soft light.",
                ],
                "usage_note": "Often used for gases and signals.",
                "emoji": "💡",
                "difficulty": 2,
            },
            {
                "item_type": "idiom",
                "headword": "Break the ice",
                "meaning": "Ease tension at the start of a meeting.",
                "example_sentences": ["Her warm smile eased tension among strangers at once."],
                "difficulty": 1,
            },
            {
                "item_type": "idiom",
                "headword": "Go the extra mile",
                "meaning": "Make more effort than is expected.",
                "example_sentences": ["She always went the extra mile for students."],
                "difficulty": 1,
            },
            {
                "item_type": "ows",
                "headword": "Bibliophile",
                "meaning": "A person who loves or collects books.",
                "example_sentences": ["The bibliophile visited every bookshop."],
                "emoji": "📚",
                "difficulty": 2,
            },
            {
                "item_type": "synonym",
                "headword": "Lucid",
                "meaning": "Clear and easy to understand.",
                "example_sentences": ["This sentence omits the target word entirely."],
                "difficulty": 1,
            },
            {
                "item_type": "synonym",
                "headword": "Calm",
                "meaning": "Peaceful and quiet.",
                "example_sentences": ["Stay calm."],
                "emoji": "12345",
                "difficulty": 1,
            },
            {
                "item_type": "synonym",
                "headword": "Brief",
                "meaning": "Short in duration.",
                "example_sentences": [
                    "Brief one.",
                    "Brief two.",
                    "Brief three.",
                    "Brief four.",
                    "Brief five.",
                ],
                "difficulty": 1,
            },
        ]
        path = tmp_path / "rich.json"
        path.write_text(json.dumps(items), encoding="utf-8")

        out = StringIO()
        err = StringIO()
        call_command("import_vocab", str(path), stdout=out, stderr=err)
        # Emit (inflected), Break the ice (idiom warn only), Go the extra mile (irregular inflection), Bibliophile (ows) -> 4 created, 3 rejected
        assert "[IMPORT] created=4 updated=0 unchanged=0 rejected=3" in out.getvalue()
        assert "WARN" in err.getvalue()
        assert "Go the extra mile" not in err.getvalue()
        emit_obj = VocabItem.objects.get(slug="emit-synonym")
        assert emit_obj.example_sentence == "Factories stopped emitting dark smoke."
        assert len(emit_obj.example_sentences) == 2
        assert emit_obj.emoji == "💡"
        assert VocabItem.objects.filter(slug="bibliophile-ows").exists()
