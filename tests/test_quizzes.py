from datetime import timedelta
from typing import Any

import pytest
from django.utils import timezone
from rest_framework.exceptions import ValidationError
from rest_framework.test import APIClient

from accounts.models import User
from quizzes.models import QuizPreset, QuizQuestion, QuizSession
from quizzes.services.generator import generate_questions
from quizzes.services.grader import (
    finalize_if_expired,
    save_quiz_answer,
    start_quiz_session,
    submit_quiz_session,
)
from study.models import UserItemProgress
from vocab.models import VocabItem


def _seed_quiz_pool():
    words = []
    for i in range(6):
        w = VocabItem.objects.create(
            item_type="synonym" if i < 3 else "antonym",
            headword=f"QWord{i}",
            slug=f"qword{i}-{'syn' if i < 3 else 'ant'}",
            meaning=f"Meaning of QWord{i}",
            synonyms=[f"wsyn{i}a", f"wsyn{i}b"],
            antonyms=[f"want{i}a", f"want{i}b"],
            example_sentence=f"Sentence {i}.",
            difficulty=(i % 3) + 1,
        )
        words.append(w)

    idioms = []
    for i in range(5):
        id_item = VocabItem.objects.create(
            item_type="idiom",
            headword=f"Idiom Phrase {i}",
            slug=f"idiom-phrase-{i}",
            meaning=f"Distinct meaning number {i} for idiom",
            synonyms=[],
            antonyms=[],
            example_sentence=f"Idiom sentence {i}.",
            difficulty=1,
        )
        idioms.append(id_item)
    return words, idioms


def _recursive_keys(obj: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys |= _recursive_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            keys |= _recursive_keys(item)
    return keys


@pytest.mark.django_db
class TestQuizGenerator:
    def test_generator_rules_reproducible_seed_and_trap_cap(self):
        words, idioms = _seed_quiz_pool()
        all_items = words + idioms

        q_a = generate_questions(
            target_items=all_items,
            all_active_items=all_items,
            question_count=8,
            mode_label="mixed",
            seed=42,
        )
        q_b = generate_questions(
            target_items=all_items,
            all_active_items=all_items,
            question_count=8,
            mode_label="mixed",
            seed=42,
        )
        assert [q.item.id for q in q_a] == [q.item.id for q in q_b]
        assert [q.options for q in q_a] == [q.options for q in q_b]

        for q in q_a:
            assert len(q.options) == 4
            assert len({o.lower() for o in q.options}) == 4
            assert 0 <= q.correct_index <= 3
            correct_text = q.options[q.correct_index]
            distractors = [o for idx, o in enumerate(q.options) if idx != q.correct_index]
            assert correct_text not in distractors

            if q.question_type == QuizQuestion.QuestionType.FIND_SYNONYM:
                syns_lower = {s.lower() for s in q.item.synonyms}
                ants_lower = {a.lower() for a in q.item.antonyms}
                assert all(d.lower() not in syns_lower for d in distractors)
                assert sum(1 for d in distractors if d.lower() in ants_lower) <= 1
            elif q.question_type == QuizQuestion.QuestionType.FIND_ANTONYM:
                syns_lower = {s.lower() for s in q.item.synonyms}
                ants_lower = {a.lower() for a in q.item.antonyms}
                assert all(d.lower() not in ants_lower for d in distractors)
                assert sum(1 for d in distractors if d.lower() in syns_lower) <= 1

    def test_generator_excludes_overlapping_synonyms_from_distractors(self):
        # Target item has synonym "shared_syn", and another word also lists "shared_syn"
        target = VocabItem.objects.create(
            item_type="synonym",
            headword="TargetWord",
            slug="targetword-syn",
            meaning="Target meaning",
            synonyms=["correct_syn", "shared_syn"],
            antonyms=["trap_ant_1", "trap_ant_2"],
            example_sentence="Target sentence.",
            difficulty=2,
        )
        VocabItem.objects.create(
            item_type="synonym",
            headword="Other1",
            slug="other1-syn",
            meaning="Other1 meaning",
            synonyms=["shared_syn", "valid_dist_1"],
            antonyms=["valid_dist_2"],
            example_sentence="Other1 sentence.",
            difficulty=2,
        )
        VocabItem.objects.create(
            item_type="antonym",
            headword="Other2",
            slug="other2-ant",
            meaning="Other2 meaning",
            synonyms=["valid_dist_3"],
            antonyms=["valid_dist_4"],
            example_sentence="Other2 sentence.",
            difficulty=2,
        )
        VocabItem.objects.create(
            item_type="synonym",
            headword="Other3",
            slug="other3-syn",
            meaning="Other3 meaning",
            synonyms=["valid_dist_5"],
            antonyms=["valid_dist_6"],
            example_sentence="Other3 sentence.",
            difficulty=2,
        )
        all_items = list(VocabItem.objects.all())
        for seed in range(10):
            qs = generate_questions(
                target_items=[target],
                all_active_items=all_items,
                question_count=1,
                mode_label="synonyms",
                seed=seed,
            )
            q = qs[0]
            distractors_lower = {
                opt.lower() for idx, opt in enumerate(q.options) if idx != q.correct_index
            }
            assert "shared_syn" not in distractors_lower
            assert "correct_syn" not in distractors_lower
            assert sum(1 for d in distractors_lower if d in {"trap_ant_1", "trap_ant_2"}) <= 1

    def test_insufficient_pool_returns_400_via_api(self):
        words, idioms = _seed_quiz_pool()
        with pytest.raises(ValidationError):
            generate_questions(
                target_items=idioms,
                all_active_items=words + idioms,
                question_count=10,
                mode_label="idioms",
            )

        user = User.objects.create_user(email="pool400@example.com", password="StrongSSC!Password9")
        client = APIClient()
        client.force_authenticate(user=user)
        resp = client.post(
            "/api/quiz/start/",
            {"preset_code": "tier1", "mode": "idioms", "question_count": 10},
            format="json",
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "validation_error"


@pytest.mark.django_db
class TestQuizGradingAndApi:
    def test_presets_seeded_and_start_hides_answers_recursively(self):
        _seed_quiz_pool()
        user = User.objects.create_user(email="quizu@example.com", password="StrongSSC!Password9")
        client = APIClient()
        client.force_authenticate(user=user)

        presets_resp = client.get("/api/quiz/presets/")
        assert presets_resp.status_code == 200
        codes = {p["code"] for p in presets_resp.json()["presets"]}
        assert codes == {"everyday", "tier1", "tier2_p1", "tier2_p23"}

        start_resp = client.post(
            "/api/quiz/start/",
            {"preset_code": "tier1", "mode": "mixed", "question_count": 6},
            format="json",
        )
        assert start_resp.status_code == 201
        payload = start_resp.json()
        assert len(payload["questions"]) == 6

        forbidden_keys = {
            "correct_index",
            "correct_option",
            "correct_answer",
            "is_correct",
            "explanation",
            "distractor_notes",
        }
        assert forbidden_keys.isdisjoint(_recursive_keys(payload))

        # In-progress GET also leaks nothing
        detail_resp = client.get(f"/api/quiz/{payload['id']}/")
        assert detail_resp.status_code == 200
        assert forbidden_keys.isdisjoint(_recursive_keys(detail_resp.json()))

    @pytest.mark.parametrize(
        "preset_code,pos_mark,neg_mark,expected_score",
        [
            ("tier1", 2.0, 0.5, 3.0),      # 2*2.0 - 2*0.5 + 1*0 = 3.0
            ("tier2_p1", 3.0, 1.0, 4.0),   # 2*3.0 - 2*1.0 + 1*0 = 4.0
            ("tier2_p23", 2.0, 0.5, 3.0),  # 2*2.0 - 2*0.5 + 1*0 = 3.0
        ],
    )
    def test_grading_math_double_submit_and_wrong_requeue(
        self, preset_code, pos_mark, neg_mark, expected_score
    ):
        _seed_quiz_pool()
        user = User.objects.create_user(
            email=f"grade_{preset_code}@example.com",
            password="StrongSSC!Password9",
        )
        preset = QuizPreset.objects.get(code=preset_code)
        assert preset.positive_mark == pos_mark
        assert preset.negative_mark == neg_mark

        session = start_quiz_session(
            user=user,
            preset=preset,
            mode="mixed",
            question_count=5,
            seed=7,
        )
        questions = list(session.questions.order_by("position"))

        # Give wrong item (questions[2]) existing progress to verify due = now without altering stability/lapses
        orig_due = timezone.now() + timedelta(days=10)
        prog = UserItemProgress.objects.create(
            user=user,
            item=questions[2].item,
            state=2,
            stability=12.5,
            difficulty=4.2,
            lapses=1,
            reps=3,
            due=orig_due,
            last_review=timezone.now() - timedelta(days=2),
        )

        # 2 correct, 2 wrong, 1 skipped
        save_quiz_answer(session=session, question_id=questions[0].id, selected_index=questions[0].correct_index, time_spent_ms=1000)
        save_quiz_answer(session=session, question_id=questions[1].id, selected_index=questions[1].correct_index, time_spent_ms=1000)
        save_quiz_answer(session=session, question_id=questions[2].id, selected_index=(questions[2].correct_index + 1) % 4, time_spent_ms=1000)
        save_quiz_answer(session=session, question_id=questions[3].id, selected_index=(questions[3].correct_index + 1) % 4, time_spent_ms=1000)

        client = APIClient()
        client.force_authenticate(user=user)
        sub1 = client.post(f"/api/quiz/{session.id}/submit/")
        assert sub1.status_code == 200
        d1 = sub1.json()
        assert d1["score"] == expected_score
        assert d1["correct_count"] == 2
        assert d1["wrong_count"] == 2
        assert d1["skipped_count"] == 1
        assert d1["requeued_count"] == 1

        prog.refresh_from_db()
        assert prog.due < orig_due
        assert prog.stability == 12.5
        assert prog.difficulty == 4.2
        assert prog.lapses == 1

        # Double submit is idempotent
        sub2 = client.post(f"/api/quiz/{session.id}/submit/")
        assert sub2.status_code == 200
        assert sub2.json()["score"] == expected_score
        assert sub2.json()["finished_at"] == d1["finished_at"]

    def test_late_answer_rejected_expired_finalisation_and_cross_user_404(self):
        _seed_quiz_pool()
        user_a = User.objects.create_user(email="qa@example.com", password="StrongSSC!Password9")
        user_b = User.objects.create_user(email="qb@example.com", password="StrongSSC!Password9")
        preset = QuizPreset.objects.get(code="tier1")

        past_start = timezone.now() - timedelta(minutes=20)
        session = start_quiz_session(
            user=user_a,
            preset=preset,
            mode="mixed",
            question_count=4,
            seconds_per_question=10,
            seed=11,
            now=past_start,
        )
        q0 = session.questions.first()

        # Answer well after deadline + 5s grace -> rejected and session marked expired
        client_a = APIClient()
        client_a.force_authenticate(user=user_a)
        late_resp = client_a.post(
            f"/api/quiz/{session.id}/answer/",
            {"question_id": q0.id, "selected_index": 0, "time_spent_ms": 500},
            format="json",
        )
        assert late_resp.status_code == 400
        session.refresh_from_db()
        assert session.status == QuizSession.Status.EXPIRED

        # Lazy expiry check on another expired session when read via GET
        session2 = start_quiz_session(
            user=user_a,
            preset=preset,
            mode="mixed",
            question_count=4,
            seconds_per_question=10,
            seed=12,
            now=past_start,
        )
        detail = client_a.get(f"/api/quiz/{session2.id}/")
        assert detail.status_code == 200
        assert detail.json()["status"] == "expired"

        # Cross-user access returns 404
        client_b = APIClient()
        client_b.force_authenticate(user=user_b)
        assert client_b.get(f"/api/quiz/{session.id}/").status_code == 404
        assert client_b.post(f"/api/quiz/{session.id}/submit/").status_code == 404
        assert client_b.post(
            f"/api/quiz/{session.id}/answer/",
            {"question_id": q0.id, "selected_index": 0, "time_spent_ms": 100},
            format="json",
        ).status_code == 404

    def test_late_submit_grades_only_answers_saved_before_deadline(self):
        _seed_quiz_pool()
        user = User.objects.create_user(email="latesub@example.com", password="StrongSSC!Password9")
        preset = QuizPreset.objects.get(code="tier1")

        # Started 60s ago with 30s limit -> deadline was 30s ago (past 5s grace)
        now_ts = timezone.now()
        started_at = now_ts - timedelta(seconds=60)
        session = start_quiz_session(
            user=user,
            preset=preset,
            mode="mixed",
            question_count=3,
            seconds_per_question=10,
            seed=21,
            now=started_at,
        )
        qs = list(session.questions.order_by("position"))

        # q0 answered BEFORE deadline; q1 saved/timestamped AFTER deadline+grace cutoff
        save_quiz_answer(
            session=session,
            question_id=qs[0].id,
            selected_index=qs[0].correct_index,
            time_spent_ms=1000,
            now=started_at + timedelta(seconds=10),
        )
        qs[1].selected_index = (qs[1].correct_index + 1) % 4
        qs[1].time_spent_ms = 900
        qs[1].answered_at = session.deadline_at + timedelta(seconds=20)
        qs[1].save(update_fields=["selected_index", "time_spent_ms", "answered_at"])

        client = APIClient()
        client.force_authenticate(user=user)
        resp = client.post(f"/api/quiz/{session.id}/submit/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "expired"
        assert data["correct_count"] == 1
        assert data["wrong_count"] == 0
        assert data["skipped_count"] == 2
        assert data["score"] == 2.0
        # Post-cutoff answer on q1 was cleared
        assert data["questions"][1]["selected_index"] is None
        assert data["questions"][1]["is_correct"] is None
