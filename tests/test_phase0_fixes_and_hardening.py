"""Phase 0 tests: apply_content_fixes, importer POS warnings, generator hardening, indexed search."""
from __future__ import annotations

import json
import random
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from django.core.management import CommandError, call_command
from django.db import connection
from rest_framework.test import APIClient

from accounts.models import User
from api.db_guard import (
    assert_throwaway_pg_connection,
    is_throwaway_db_name,
    require_throwaway_database,
)
from quizzes.services.generator import generate_questions
from quizzes.services.grader import start_quiz_session
from study.services.fsrs_service import build_queue
from vocab.models import VocabItem
from vocab.services.question_generator import build_question_for_item


def _make_word(
    headword: str,
    *,
    item_type: str = "synonym",
    slug: str | None = None,
    pos: str = "adjective",
    synonyms: list[str] | None = None,
    antonyms: list[str] | None = None,
    example: str | None = None,
    difficulty: int = 2,
    hindi_gloss: str = "",
) -> VocabItem:
    return VocabItem.objects.create(
        item_type=item_type,
        headword=headword,
        slug=slug or f"{headword.lower().replace(' ', '-')}-{item_type}",
        part_of_speech=pos,
        meaning=f"Definition of {headword}.",
        hindi_gloss=hindi_gloss,
        synonyms=synonyms if synonyms is not None else [f"{headword.lower()}_syn1"],
        antonyms=antonyms if antonyms is not None else [f"{headword.lower()}_ant1"],
        example_sentence=example or f"The speaker remained {headword} throughout.",
        example_sentences=[example or f"The speaker remained {headword} throughout."],
        difficulty=difficulty,
    )


@pytest.mark.django_db
class TestApplyContentFixes:
    def test_dry_run_writes_nothing_real_run_logs_and_is_idempotent(self, tmp_path):
        item = _make_word(
            "Feign",
            item_type="synonym",
            pos="verb",
            synonyms=["pretend"],
            antonyms=["reveal", "disclose", "mean"],
        )
        manifest = {
            "fixes": [
                {
                    "headword": "Feign",
                    "item_type": "synonym",
                    "reason": "Remove wrong antonym mean and expand synonyms.",
                    "changes": {
                        "remove_from_list": {"antonyms": ["mean"]},
                        "set": {"synonyms": ["pretend", "fake", "simulate", "sham"]},
                    },
                }
            ]
        }
        fix_path = tmp_path / "fixes.json"
        fix_path.write_text(json.dumps(manifest), encoding="utf-8")
        log_path = tmp_path / "fix_log.json"

        # Dry run rolls back DB changes and writes no log
        out_dry = StringIO()
        call_command(
            "apply_content_fixes",
            str(fix_path),
            dry_run=True,
            log_path=str(log_path),
            stdout=out_dry,
            stderr=StringIO(),
        )
        assert "[DRY RUN] total=1 updated=1 unchanged=0" in out_dry.getvalue()
        assert "Before antonyms: ['reveal', 'disclose', 'mean']" in out_dry.getvalue()
        assert "After  antonyms: ['reveal', 'disclose']" in out_dry.getvalue()
        assert not log_path.exists()
        item.refresh_from_db()
        assert item.antonyms == ["reveal", "disclose", "mean"]

        # Real run persists atomically and writes log
        out_real = StringIO()
        call_command(
            "apply_content_fixes",
            str(fix_path),
            log_path=str(log_path),
            stdout=out_real,
            stderr=StringIO(),
        )
        assert "[APPLIED] total=1 updated=1 unchanged=0" in out_real.getvalue()
        assert log_path.exists()
        item.refresh_from_db()
        assert item.synonyms == ["pretend", "fake", "simulate", "sham"]
        assert item.antonyms == ["reveal", "disclose"]
        assert "fake" in item.search_text

        # Second run is idempotent
        out_again = StringIO()
        call_command(
            "apply_content_fixes",
            str(fix_path),
            log_path=str(log_path),
            stdout=out_again,
            stderr=StringIO(),
        )
        assert "[APPLIED] total=1 updated=0 unchanged=1" in out_again.getvalue()

    def test_transaction_rolls_back_all_when_later_fix_fails(self, tmp_path):
        item = _make_word("Feign", pos="verb", synonyms=["pretend"], antonyms=["reveal", "mean"])
        manifest = {
            "fixes": [
                {
                    "headword": "Feign",
                    "item_type": "synonym",
                    "reason": "First fix",
                    "changes": {"remove_from_list": {"antonyms": ["mean"]}},
                },
                {
                    "headword": "DoesNotExistWord",
                    "item_type": "synonym",
                    "reason": "Broken second fix",
                    "changes": {"set": {"part_of_speech": "noun"}},
                },
            ]
        }
        fix_path = tmp_path / "broken.json"
        fix_path.write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(CommandError):
            call_command("apply_content_fixes", str(fix_path), stdout=StringIO(), stderr=StringIO())
        item.refresh_from_db()
        assert "mean" in item.antonyms


@pytest.mark.django_db
class TestImporterPosAndTenseWarnings:
    def test_warns_on_past_tense_ed_multiword_phrase_and_hyphenated_without_mutating(self, tmp_path):
        rows = [
            {
                "item_type": "antonym",
                "headword": "Denounce",
                "part_of_speech": "verb",
                "meaning": "Publicly declare something wrong.",
                "synonyms": ["condemn"],
                "antonyms": ["praise", "defended"],
                "example_sentence": "Groups denounce unsafe conditions.",
                "difficulty": 2,
            },
            {
                "item_type": "antonym",
                "headword": "Altercation",
                "part_of_speech": "noun",
                "meaning": "A noisy argument.",
                "synonyms": ["quarrel"],
                "antonyms": ["friendly discussion", "calm-down"],
                "example_sentence": "An altercation broke out.",
                "difficulty": 3,
            },
        ]
        path = tmp_path / "warnings.json"
        path.write_text(json.dumps(rows), encoding="utf-8")

        out = StringIO()
        err = StringIO()
        call_command("import_vocab", str(path), stdout=out, stderr=err)
        assert "[IMPORT] created=2 updated=0 unchanged=0 rejected=0" in out.getvalue()
        err_text = err.getvalue()
        assert "defended" in err_text
        assert "friendly discussion" in err_text
        assert "calm-down" in err_text
        # Does not silently mutate data
        assert VocabItem.objects.get(slug="denounce-antonym").antonyms == ["praise", "defended"]


@pytest.mark.django_db
class TestGeneratorHardeningAndDedupe:
    def test_pos_match_and_fallback_metadata(self):
        target = _make_word("Lucid", pos="adjective", synonyms=["clear"], antonyms=["murky"])
        # Same POS pool >= 3 -> no fallback
        _make_word("Bright", pos="adjective", synonyms=["radiant"], antonyms=["dim"])
        _make_word("Crisp", pos="adjective", synonyms=["sharp"], antonyms=["blurry"])
        _make_word("Vivid", pos="adjective", synonyms=["graphic"], antonyms=["faint"])
        # Different POS item should be skipped when >= 3 same-POS exist
        _make_word("Run", item_type="antonym", pos="verb", synonyms=["sprint"], antonyms=["halt"])

        all_items = list(VocabItem.objects.all())
        q = build_question_for_item(
            position=1,
            item=target,
            question_type="find_synonym",
            all_active_items=all_items,
            rng=random.Random(7),
        )
        assert q.metadata["pos_fallback"] is False
        assert "sprint" not in q.options and "halt" not in q.options

        # Fallback recorded when < 3 same-POS candidates
        noun_target = _make_word("Courage", pos="noun", synonyms=["bravery"], antonyms=["fear"])
        q_fb = build_question_for_item(
            position=1,
            item=noun_target,
            question_type="find_synonym",
            all_active_items=list(VocabItem.objects.all()),
            rng=random.Random(7),
        )
        assert q_fb.metadata["pos_fallback"] is True

    def test_two_hop_synonym_guard_and_fill_blank_pos_pairwise(self):
        # Outgoing has synonym "friendly"; Pleasant also lists "friendly" -> 2-hop guard blocks Pleasant!
        outgoing = _make_word(
            "Outgoing",
            item_type="antonym",
            pos="adjective",
            synonyms=["sociable", "friendly"],
            antonyms=["reserved"],
            example="Her outgoing nature welcomed newcomers.",
        )
        _make_word(
            "Pleasant",
            pos="adjective",
            synonyms=["friendly", "cordial"],
            antonyms=["rude"],
            example="A pleasant afternoon.",
        )
        # Valid non-synonym same-POS distractors
        _make_word("Fatal", pos="adjective", synonyms=["deadly"], antonyms=["harmless"])
        _make_word("Brief", pos="adjective", synonyms=["short"], antonyms=["long"])
        _make_word("Bleak", pos="adjective", synonyms=["grim"], antonyms=["cheerful"])
        # Verb must never appear in adjective fill_blank
        _make_word("Shatter", pos="verb", synonyms=["smash"], antonyms=["mend"])

        all_items = list(VocabItem.objects.all())
        for s in range(15):
            q = build_question_for_item(
                position=1,
                item=outgoing,
                question_type="fill_blank",
                all_active_items=all_items,
                rng=random.Random(s),
            )
            assert q.question_type == "fill_blank"
            opts_low = {o.lower() for o in q.options}
            assert "pleasant" not in opts_low
            assert "cordial" not in opts_low
            assert "shatter" not in opts_low

    def test_odd_one_out_skips_mixed_pos_and_falls_back(self):
        broken = _make_word(
            "Deteriorate",
            item_type="synonym",
            pos="verb",
            synonyms=["worsen", "dilapidated", "retrogression"],
            antonyms=["improve"],
        )
        _make_word("Repair", pos="verb", synonyms=["mend"], antonyms=["break"])
        _make_word("Build", pos="verb", synonyms=["construct"], antonyms=["destroy"])
        _make_word("Create", pos="verb", synonyms=["make"], antonyms=["erase"])

        q = build_question_for_item(
            position=1,
            item=broken,
            question_type="odd_one_out",
            all_active_items=list(VocabItem.objects.all()),
            rng=random.Random(3),
        )
        assert q.question_type == "find_synonym"

    def test_normalized_headword_dedupe_in_study_quiz_and_practice(self):
        user = User.objects.create_user(email="dedupe@example.com", password="StrongSSC!Password9")
        # Same normalized headword across two item_types
        _make_word(
            "Indispensable",
            item_type="antonym",
            slug="indispensable-antonym",
            synonyms=["essential", "vital"],
            antonyms=["optional"],
        )
        _make_word(
            "Indispensable",
            item_type="ows",
            slug="indispensable-ows",
            synonyms=["crucial"],
            antonyms=["expendable"],
        )
        _make_word("Candor", item_type="synonym", synonyms=["frankness"], antonyms=["guile"])
        _make_word("Brief", item_type="synonym", synonyms=["terse"], antonyms=["verbose"])
        _make_word("Lucid", item_type="synonym", synonyms=["clear"], antonyms=["vague"])
        _make_word("Frugal", item_type="ows", synonyms=["thrifty"], antonyms=["lavish"])
        _make_word("Novice", item_type="ows", synonyms=["beginner"], antonyms=["expert"])
        _make_word("Veteran", item_type="ows", synonyms=["seasoned"], antonyms=["rookie"])
        _make_word("Bite the bullet", item_type="idiom", pos="", synonyms=[], antonyms=[])
        _make_word("Break the ice", item_type="idiom", pos="", synonyms=[], antonyms=[])
        _make_word("Cut corners", item_type="idiom", pos="", synonyms=[], antonyms=[])
        _make_word("Hit the sack", item_type="idiom", pos="", synonyms=[], antonyms=[])

        queue = build_queue(user, limit=20)
        q_norms = [c.item.headword.lower() for c in queue.cards]
        assert q_norms.count("indispensable") == 1

        # Quiz dedupes normalized headwords even if two identical-norm synonym/antonym items exist
        _make_word(
            "Candor!",
            item_type="antonym",
            slug="candor-bang-antonym",
            synonyms=["honesty"],
            antonyms=["deceit"],
        )
        qs = generate_questions(
            target_items=list(VocabItem.objects.all()),
            all_active_items=list(VocabItem.objects.all()),
            question_count=3,
            mode_label="mixed",
            seed=42,
        )
        assert len({q.item.headword.lower().rstrip("!") for q in qs}) == 3

        # Practice batch also never emits duplicate normalized headword across all 10 unique norms
        client = APIClient()
        client.force_authenticate(user=user)
        resp = client.post("/api/practice/next/", {"track": "daily", "count": 10}, format="json")
        assert resp.status_code == 200
        prompts_items = [q["item_id"] for q in resp.json()["questions"]]
        hws = list(VocabItem.objects.filter(id__in=prompts_items).values_list("headword", flat=True))
        norms = [h.lower().rstrip("!") for h in hws]
        assert len(norms) == len(set(norms)) == 10
        assert norms.count("indispensable") == 1
        assert norms.count("candor") == 1

    def test_quiz_start_seed_determinism_and_bounded_queries(self, django_assert_max_num_queries):
        user = User.objects.create_user(email="qbound@example.com", password="StrongSSC!Password9")
        for i in range(40):
            _make_word(
                f"BoundedWord{i}",
                item_type="synonym" if i % 2 == 0 else "antonym",
                pos="adjective",
                synonyms=[f"bsyn{i}a", f"bsyn{i}b"],
                antonyms=[f"bant{i}a", f"bant{i}b"],
                difficulty=(i % 4) + 1,
            )
        from quizzes.models import QuizPreset

        preset = QuizPreset.objects.create(
            code="bounded_test",
            name="Bounded Test",
            description="Test",
            question_count=5,
            positive_mark=2.0,
            negative_mark=0.5,
            seconds_per_question=15,
            allowed_item_types=["synonym", "antonym"],
        )
        with django_assert_max_num_queries(18):
            s1 = start_quiz_session(user=user, preset=preset, mode="mixed", seed=42)
        s2 = start_quiz_session(user=user, preset=preset, mode="mixed", seed=42)
        assert list(s1.questions.order_by("position").values_list("item_id", "options")) == list(
            s2.questions.order_by("position").values_list("item_id", "options")
        )


@pytest.mark.django_db
class TestIndexedLibrarySearch:
    def test_search_text_populated_and_pg_trgm_plan_valid(self):
        user = User.objects.create_user(email="idxsearch@example.com", password="StrongSSC!Password9")
        item = _make_word(
            "Lucid",
            pos="adjective",
            hindi_gloss="स्पष्ट",
            synonyms=["clear", "pellucid"],
            antonyms=["murky"],
        )
        assert "lucid" in item.search_text
        assert "pellucid" in item.search_text
        assert "स्पष्ट" in item.search_text

        client = APIClient()
        client.force_authenticate(user=user)
        assert client.get("/api/vocab/items/?q=स्पष्ट").json()["count"] == 1
        assert client.get("/api/vocab/items/?q=pelluc").json()["count"] == 1
        assert client.get("/api/vocab/items/?q=lucd").json()["count"] == 1
        assert client.get("/api/vocab/items/?q=%_[]'").status_code == 200

        # Verify EXPLAIN runs cleanly without unindexed array_to_string
        with connection.cursor() as cur:
            cur.execute(
                "EXPLAIN (FORMAT TEXT) SELECT id FROM vocab_vocabitem WHERE is_active = true AND (search_text LIKE %s OR headword %% %s OR %s <%% search_text)",
                ["%lucd%", "lucd", "lucd"],
            )
            plan_text = "\n".join(r[0] for r in cur.fetchall())
        assert "array_to_string" not in plan_text


@pytest.mark.django_db
class TestPhase0ApprovedManifest:
    def test_approved_phase0_fixes_values_match_owner_edits(self):
        manifest_path = Path(__file__).resolve().parent.parent / "data" / "fixes" / "phase0_fixes.json"
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        by_key = {(f["headword"], f["item_type"]): f["changes"] for f in payload["fixes"]}

        assert by_key[("Deteriorate", "synonym")]["set"]["synonyms"] == [
            "worsen",
            "decline",
            "degenerate",
        ]
        assert by_key[("Deteriorate", "synonym")]["set"]["antonyms"] == [
            "improve",
            "recover",
            "ameliorate",
            "thrive",
            "flourish",
        ]
        assert by_key[("Retaliate", "synonym")]["set"]["synonyms"] == [
            "avenge",
            "counterattack",
            "repay",
        ]
        assert by_key[("Feign", "synonym")]["set"]["synonyms"] == [
            "pretend",
            "fake",
            "simulate",
        ]


@pytest.mark.django_db
class TestThrowawayDatabaseGuard:
    def test_db_name_tokens(self):
        assert is_throwaway_db_name("test_lexisprint_ssc") is True
        assert is_throwaway_db_name("lexisprint_explain_tmp") is True
        assert is_throwaway_db_name("lexisprint_throwaway_copy") is True
        assert is_throwaway_db_name("lexisprint_ssc") is False
        assert is_throwaway_db_name("") is False

    def test_require_throwaway_database_allows_pytest_and_blocks_live_name(self, settings, monkeypatch):
        active = require_throwaway_database("unit test check")
        assert "test" in active.lower()

        # Block when configured settings DB name does not contain tmp/test/throwaway
        bad_dbs = {
            **settings.DATABASES,
            "default": {**settings.DATABASES["default"], "NAME": "lexisprint_ssc"},
        }
        monkeypatch.setattr(settings, "DATABASES", bad_dbs)
        with pytest.raises(RuntimeError, match="Refusing"):
            require_throwaway_database("synthetic write")

    def test_assert_throwaway_pg_connection_blocks_non_throwaway_current_database(self):
        fake_cur = MagicMock()
        fake_cur.fetchone.return_value = ("lexisprint_ssc",)
        fake_conn = MagicMock()
        fake_conn.cursor.return_value.__enter__.return_value = fake_cur

        with pytest.raises(RuntimeError, match="lexisprint_ssc"):
            assert_throwaway_pg_connection(fake_conn, operation="synthetic benchmark")

        fake_cur.fetchone.return_value = ("lexisprint_throwaway_verify",)
        assert assert_throwaway_pg_connection(fake_conn) == "lexisprint_throwaway_verify"
