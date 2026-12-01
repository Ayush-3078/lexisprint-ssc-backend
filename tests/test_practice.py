import json
import random
from datetime import datetime, timedelta
from datetime import timezone as dt_timezone
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from django.core.management import call_command
from django.utils import timezone
from rest_framework.exceptions import ValidationError
from rest_framework.test import APIClient

from accounts.models import User
from practice.constants import compute_level_info, cumulative_xp_for_level
from practice.models import PracticeProgress, PracticeQuestion
from practice.services.grader import grade_practice_answer
from practice.services.selector import generate_practice_batch, select_from_buckets
from quizzes.models import QuizPreset
from quizzes.services.grader import save_quiz_answer, start_quiz_session, submit_quiz_session
from study.services.fsrs_service import review_item
from vocab.models import VocabItem


def _seed_practice_pool():
    words = []
    for i in range(6):
        words.append(
            VocabItem.objects.create(
                item_type="synonym" if i < 3 else "antonym",
                headword=f"PWord{i}",
                slug=f"pword-{i}",
                meaning=f"Meaning of PWord{i}",
                simple_explanation=f"Plain meaning of PWord{i}.",
                synonyms=[f"psyn{i}a", f"psyn{i}b"],
                antonyms=[f"pant{i}a", f"pant{i}b"],
                example_sentence=f"PWord{i} appeared in class.",
                example_sentences=[f"PWord{i} appeared in class.", f"Using PWord{i} daily helps."],
                usage_note=f"Note for PWord{i}",
                emoji="📘",
                difficulty=(i % 3) + 1,
            )
        )
    idioms = []
    for i in range(5):
        idioms.append(
            VocabItem.objects.create(
                item_type="idiom",
                headword=f"PIdiom {i}",
                slug=f"pidiom-{i}",
                meaning=f"Distinct idiom explanation {i}",
                example_sentence=f"They talked about PIdiom {i}.",
                example_sentences=[f"They talked about PIdiom {i}."],
                difficulty=1,
            )
        )
    ows_path = Path(__file__).resolve().parent.parent / "data" / "curated" / "sample_ows_6.json"
    call_command("import_vocab", str(ows_path), stdout=StringIO())
    return words, idioms, list(VocabItem.objects.filter(item_type="ows").order_by("id"))


def _recursive_keys(obj: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys |= _recursive_keys(v)
    elif isinstance(obj, list):
        for x in obj:
            keys |= _recursive_keys(x)
    return keys


@pytest.mark.django_db
class TestPracticeGenerationAndSelection:
    def test_seeded_generation_across_all_four_tracks_and_distractor_rules(self):
        _seed_practice_pool()
        user = User.objects.create_user(email="pgen@example.com", password="StrongSSC!Password9")

        for track, expected_qtype in [
            ("synonyms", "find_synonym"),
            ("antonyms", "find_antonym"),
            ("ows", "ows_word"),
            ("idioms", "idiom_meaning"),
        ]:
            qs_a = generate_practice_batch(user=user, track=track, count=4, seed=99)
            PracticeQuestion.objects.filter(user=user).delete()
            qs_b = generate_practice_batch(user=user, track=track, count=4, seed=99)

            assert [q.item_id for q in qs_a] == [q.item_id for q in qs_b]
            assert [q.options for q in qs_a] == [q.options for q in qs_b]
            assert len({q.item_id for q in qs_a}) == 4

            for q in qs_a:
                assert q.question_type == expected_qtype
                assert len(q.options) == 4
                assert len({o.lower() for o in q.options}) == 4
                correct_opt = q.options[q.correct_index]
                distractors = [o for idx, o in enumerate(q.options) if idx != q.correct_index]

                if track == "synonyms":
                    syns_l = {s.lower() for s in q.item.synonyms}
                    ants_l = {a.lower() for a in q.item.antonyms}
                    assert correct_opt.lower() in syns_l
                    assert all(d.lower() not in syns_l for d in distractors)
                    assert sum(1 for d in distractors if d.lower() in ants_l) <= 1
                elif track == "antonyms":
                    syns_l = {s.lower() for s in q.item.synonyms}
                    ants_l = {a.lower() for a in q.item.antonyms}
                    assert correct_opt.lower() in ants_l
                    assert all(d.lower() not in ants_l for d in distractors)
                    assert sum(1 for d in distractors if d.lower() in syns_l) <= 1
                elif track == "ows":
                    assert correct_opt == q.item.headword
                    assert q.prompt.startswith("Which one word means:")
                    assert q.item.headword.lower() not in {d.lower() for d in distractors}
                else:
                    assert correct_opt == q.item.meaning
                    assert q.prompt.startswith("What does the idiom")

    def test_bucket_weights_redistribution_and_exclude_ids(self):
        words, _idioms, _ows = _seed_practice_pool()
        rng = random.Random(12)

        # Full buckets on count=10 -> expects 4 mistake_bank, ~2-3 unseen, ~2-3 low_mastery, 1 mastered
        buckets_full = {
            "mistake_bank": [type("Obj", (), {"id": i})() for i in range(1, 11)],
            "unseen": [type("Obj", (), {"id": i})() for i in range(11, 21)],
            "low_mastery": [type("Obj", (), {"id": i})() for i in range(21, 31)],
            "mastered": [type("Obj", (), {"id": i})() for i in range(31, 41)],
        }
        picked = select_from_buckets(buckets_full, 10, rng)
        ids = [o.id for o in picked]
        assert len(ids) == 10 and len(set(ids)) == 10
        assert sum(1 for i in ids if 1 <= i <= 10) == 4
        assert sum(1 for i in ids if 31 <= i <= 40) == 1

        # Empty mistake_bank and mastered -> redistributes across unseen + low_mastery
        buckets_sparse = {
            "mistake_bank": [],
            "unseen": [type("Obj", (), {"id": i})() for i in range(100, 106)],
            "low_mastery": [type("Obj", (), {"id": i})() for i in range(200, 206)],
            "mastered": [],
        }
        picked_sparse = select_from_buckets(buckets_sparse, 6, rng)
        assert len(picked_sparse) == 6
        assert len({o.id for o in picked_sparse}) == 6

        # Database exclude_ids and no-repeat guarantee
        user = User.objects.create_user(email="excl@example.com", password="StrongSSC!Password9")
        excluded = [words[0].id, words[1].id]
        batch = generate_practice_batch(
            user=user, track="synonyms", count=4, exclude_ids=excluded, seed=5
        )
        batch_ids = [q.item_id for q in batch]
        assert len(batch_ids) == 4 and len(set(batch_ids)) == 4
        assert set(excluded).isdisjoint(batch_ids)

    def test_too_small_pool_returns_400_with_missing_count(self):
        # Create only 2 OWS items (need 4 minimum)
        VocabItem.objects.create(
            item_type="ows",
            headword="OnlyOne",
            slug="onlyone-ows",
            meaning="Only one sample OWS definition.",
            example_sentence="OnlyOne is rare.",
            difficulty=2,
        )
        VocabItem.objects.create(
            item_type="ows",
            headword="OnlyTwo",
            slug="onlytwo-ows",
            meaning="Only two sample OWS definition.",
            example_sentence="OnlyTwo is rare.",
            difficulty=2,
        )
        user = User.objects.create_user(email="small@example.com", password="StrongSSC!Password9")
        client = APIClient()
        client.force_authenticate(user=user)

        resp = client.post("/api/practice/next/", {"track": "ows", "count": 4}, format="json")
        assert resp.status_code == 400
        msg = json.dumps(resp.json())
        assert "2 more" in msg


@pytest.mark.django_db
class TestPracticeMasteryXpStreakAndApi:
    def test_level_curve_function(self):
        assert cumulative_xp_for_level(0) == 0
        assert cumulative_xp_for_level(1) == 100
        assert cumulative_xp_for_level(2) == 283
        assert cumulative_xp_for_level(3) == 520

        assert compute_level_info(0) == {
            "level": 0,
            "xp_into_level": 0,
            "xp_for_next_level": 100,
            "next_level_threshold": 100,
            "xp_to_next_level": 100,
        }
        assert compute_level_info(150)["level"] == 1
        assert compute_level_info(150)["xp_into_level"] == 50
        assert compute_level_info(150)["xp_for_next_level"] == 183

    def test_mastery_mistake_bank_xp_combo_cap_and_idempotency(self):
        words, _idioms, _ows = _seed_practice_pool()
        user = User.objects.create_user(email="xp@example.com", password="StrongSSC!Password9")
        now = timezone.now()

        # Answer word0 WRONG -> in_mistake_bank=True, mastery=0, wrong_count=1, XP=2
        q_wrong = generate_practice_batch(user=user, track="synonyms", count=1, seed=1)[0]
        item0 = q_wrong.item
        wrong_idx = (q_wrong.correct_index + 1) % 4
        r0 = grade_practice_answer(
            user=user,
            question_id=q_wrong.id,
            selected_index=wrong_idx,
            time_ms=1500,
            combo=99,  # ignored!
            now=now,
        )
        assert r0["correct"] is False
        assert r0["xp_gained"] == 2
        assert r0["in_mistake_bank_after"] is True
        assert r0["mastery_level_after"] == 0
        assert "feedback" in r0

        # Idempotent replay on same question returns 0 XP
        r0_dup = grade_practice_answer(
            user=user,
            question_id=q_wrong.id,
            selected_index=q_wrong.correct_index,
            time_ms=500,
            now=now + timedelta(seconds=2),
        )
        assert r0_dup["xp_gained"] == 0
        assert r0_dup["xp_total"] == 2

        # Answer 7 consecutive questions correctly within 5 minutes (testing combo cap +10 and mastery 1,2,3)
        # First answer a different word on 1st hit to avoid disturbing item0 streak, then answer item0 3 times cleanly
        xp_running = 2
        for step in range(7):
            q = PracticeQuestion.objects.create(
                user=user,
                item=item0,
                track="synonyms",
                question_type="find_synonym",
                prompt=f"Pick syn {step}",
                options=["a", "b", "c", "d"],
                correct_index=0,
                distractor_notes={"1": "wrong"},
            )
            res = grade_practice_answer(
                user=user,
                question_id=q.id,
                selected_index=0,
                time_ms=1000,
                combo=999,  # spoofed client combo must NEVER be trusted
                now=now + timedelta(seconds=10 + step),
            )
            prog = PracticeProgress.objects.get(user=user, item=item0, track="synonyms")
            expected_base = 15 if step < 3 else 10  # first 3 are in mistake bank; leaves at streak 3!
            expected_combo = min(10, step * 2)
            assert res["xp_gained"] == expected_base + expected_combo
            xp_running += res["xp_gained"]
            assert res["xp_total"] == xp_running
            if step == 0:
                assert prog.in_mistake_bank is True and prog.mastery_level == 0
            elif step == 1:
                assert prog.in_mistake_bank is True and prog.mastery_level == 1  # streak 2 -> M1
            elif step == 2:
                assert prog.in_mistake_bank is False and prog.mastery_level == 1  # streak 3 exits bank
            elif step == 3:
                assert prog.mastery_level == 2  # streak 4 -> M2
            elif step == 5:
                assert prog.mastery_level == 3  # streak 6 -> M3

    def test_no_answer_leakage_cross_user_404_display_name_and_shared_streak(
        self, django_assert_max_num_queries
    ):
        _seed_practice_pool()
        user_a = User.objects.create_user(
            email="alpha.user@example.com", password="StrongSSC!Password9"
        )
        user_b = User.objects.create_user(
            email="beta@example.com", password="StrongSSC!Password9", name="Beta"
        )

        client_a = APIClient()
        client_a.force_authenticate(user=user_a)

        # /api/auth/me/ fallback display_name = email prefix when name/display_name blank
        me_a = client_a.get("/api/auth/me/").json()
        assert me_a["user"]["display_name"] == "alpha.user"

        # Zero-data /home/ and /tracks/ return 200 with no 500s + bounded query counts
        with django_assert_max_num_queries(14):
            home0 = client_a.get("/api/practice/home/")
        assert home0.status_code == 200
        h0_data = home0.json()
        assert h0_data["display_name"] == "alpha.user"
        assert h0_data["xp_total"] == 0
        assert h0_data["daily_goal_xp"] == 50
        assert h0_data["word_of_the_day"] is not None

        with django_assert_max_num_queries(10):
            tracks0 = client_a.get("/api/practice/tracks/")
        assert tracks0.status_code == 200
        assert all(t["can_start"] is True for t in tracks0.json()["tracks"])

        # /next/ leaks ZERO answer fields recursively
        with django_assert_max_num_queries(8):
            next_resp = client_a.post(
                "/api/practice/next/", {"track": "ows", "count": 4}, format="json"
            )
        assert next_resp.status_code == 200
        next_json = next_resp.json()
        forbidden = {"correct_index", "is_correct", "explanation", "distractor_notes"}
        assert forbidden.isdisjoint(_recursive_keys(next_json))

        # Cross-user answer returns 404
        client_b = APIClient()
        client_b.force_authenticate(user=user_b)
        qid = next_json["questions"][0]["id"]
        assert (
            client_b.post(
                "/api/practice/answer/",
                {"question_id": qid, "selected_index": 0, "time_ms": 500},
                format="json",
            ).status_code
            == 404
        )

        # PATCH daily_goal_xp on preferences
        assert (
            client_a.patch("/api/auth/preferences/", {"daily_goal_xp": 10}, format="json").status_code
            == 400
        )
        assert (
            client_a.patch("/api/auth/preferences/", {"daily_goal_xp": 80}, format="json").status_code
            == 200
        )

        # Shared streak across Study -> Quiz -> Practice over consecutive IST days
        day1 = datetime(2026, 11, 28, 10, 0, tzinfo=dt_timezone.utc)
        day2 = datetime(2026, 11, 29, 10, 0, tzinfo=dt_timezone.utc)
        day3 = datetime(2026, 11, 30, 10, 0, tzinfo=dt_timezone.utc)

        first_item = VocabItem.objects.first()
        review_item(user=user_a, item=first_item, rating=3, reaction_ms=2000, now=day1)
        user_a.refresh_from_db()
        assert user_a.current_streak == 1

        preset = QuizPreset.objects.get(code="tier1")
        qsess = start_quiz_session(
            user=user_a, preset=preset, mode="mixed", question_count=4, seed=2, now=day2
        )
        qq0 = qsess.questions.first()
        save_quiz_answer(session=qsess, question_id=qq0.id, selected_index=0, time_spent_ms=500, now=day2)
        submit_quiz_session(qsess, now=day2)
        user_a.refresh_from_db()
        assert user_a.current_streak == 2

        grade_practice_answer(
            user=user_a, question_id=qid, selected_index=0, time_ms=1000, now=day3
        )
        user_a.refresh_from_db()
        assert user_a.current_streak == 3

        # Mistakes list & manual clear
        if not PracticeProgress.objects.filter(user=user_a, in_mistake_bank=True).exists():
            qid2 = next_json["questions"][1]["id"]
            pq2 = PracticeQuestion.objects.get(pk=qid2)
            client_a.post(
                "/api/practice/answer/",
                {"question_id": qid2, "selected_index": (pq2.correct_index + 1) % 4, "time_ms": 500},
                format="json",
            )
        mistakes = client_a.get("/api/practice/mistakes/?track=ows")
        assert mistakes.status_code == 200
        assert mistakes.json()["count"] >= 1
        mistake_item_id = mistakes.json()["results"][0]["item_id"]
        clr = client_a.post(f"/api/practice/mistakes/{mistake_item_id}/clear/?track=ows")
        assert clr.status_code == 200
        assert clr.json()["cleared_count"] == 1

    def test_prune_practice_questions_command(self):
        _seed_practice_pool()
        user = User.objects.create_user(email="prune@example.com", password="StrongSSC!Password9")
        batch = generate_practice_batch(user=user, track="synonyms", count=3, seed=1)
        now = timezone.now()

        # Make batch[0] old + unanswered (should delete), batch[1] old + answered (keep), batch[2] fresh (keep)
        PracticeQuestion.objects.filter(pk=batch[0].id).update(created_at=now - timedelta(hours=30))
        PracticeQuestion.objects.filter(pk=batch[1].id).update(
            created_at=now - timedelta(hours=30), answered_at=now - timedelta(hours=29), is_correct=True
        )

        out = StringIO()
        call_command("prune_practice_questions", stdout=out)
        assert "Deleted 1" in out.getvalue()
        assert not PracticeQuestion.objects.filter(pk=batch[0].id).exists()
        assert PracticeQuestion.objects.filter(pk=batch[1].id).exists()
        assert PracticeQuestion.objects.filter(pk=batch[2].id).exists()

    def test_variety_fill_blank_and_odd_one_out_generation_and_grading(self):
        words, _idioms, _ows = _seed_practice_pool()
        # Ensure at least one word has 3+ synonyms so odd_one_out can trigger cleanly
        words[0].synonyms = ["psyn0a", "psyn0b", "psyn0c"]
        words[0].save()

        user = User.objects.create_user(email="variety@example.com", password="StrongSSC!Password9")
        client = APIClient()
        client.force_authenticate(user=user)

        resp = client.post(
            "/api/practice/next/",
            {"track": "synonyms", "count": 5, "variety": True},
            format="json",
        )
        assert resp.status_code == 200
        q_list = resp.json()["questions"]
        assert len(q_list) == 5

        qtypes = [q["question_type"] for q in q_list]
        assert "find_synonym" in qtypes
        assert "fill_blank" in qtypes

        # Verify fill_blank prompt blanks out headword & grades cleanly
        fill_q = next(q for q in q_list if q["question_type"] == "fill_blank")
        assert "_____" in fill_q["prompt"]
        pq = PracticeQuestion.objects.get(pk=fill_q["id"])
        assert pq.options[pq.correct_index].lower() == pq.item.headword.lower()

        ans = client.post(
            "/api/practice/answer/",
            {"question_id": fill_q["id"], "selected_index": pq.correct_index, "time_ms": 1100},
            format="json",
        )
        assert ans.status_code == 200
        assert ans.json()["correct"] is True
        assert "completes the sentence naturally" in ans.json()["feedback"]["distractor_explanation"]

        # Verify odd_one_out directly on word with 3+ synonyms & 1+ antonym
        from vocab.services.question_generator import build_question_for_item

        odd_gq = build_question_for_item(
            position=1,
            item=words[0],
            question_type="odd_one_out",
            all_active_items=words,
            rng=random.Random(12),
            prompt_style="practice",
        )
        assert odd_gq.question_type == "odd_one_out"
        assert odd_gq.options[odd_gq.correct_index] in words[0].antonyms
        for idx, opt in enumerate(odd_gq.options):
            if idx != odd_gq.correct_index:
                assert opt in words[0].synonyms

    def test_daily_mix_and_custom_word_list_practice(self):
        from vocab.models import WordList

        words, idioms, _ows = _seed_practice_pool()
        user = User.objects.create_user(email="dailymix@example.com", password="StrongSSC!Password9")
        client = APIClient()
        client.force_authenticate(user=user)

        daily_resp = client.post(
            "/api/practice/next/",
            {"track": "daily", "count": 6, "variety": True},
            format="json",
        )
        assert daily_resp.status_code == 200
        qs = daily_resp.json()["questions"]
        assert len(qs) == 6
        tracks_seen = {q["track"] for q in qs}
        assert len(tracks_seen) >= 2

        # Answer one Daily Mix question cleanly
        q0 = PracticeQuestion.objects.get(pk=qs[0]["id"])
        ans = client.post(
            "/api/practice/answer/",
            {"question_id": q0.id, "selected_index": q0.correct_index, "time_ms": 900},
            format="json",
        )
        assert ans.status_code == 200
        assert ans.json()["correct"] is True

        # Custom WordList practice
        wl = WordList.objects.create(user=user, name="My Weekend Focus")
        wl.items.add(words[0], idioms[0])
        list_resp = client.post(
            "/api/practice/next/",
            {"track": "daily", "count": 5, "list_id": wl.id, "variety": True},
            format="json",
        )
        assert list_resp.status_code == 200
        list_qs = list_resp.json()["questions"]
        assert len(list_qs) == 2
        assert {q["item_id"] for q in list_qs} == {words[0].id, idioms[0].id}
