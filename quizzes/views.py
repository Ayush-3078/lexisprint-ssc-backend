from django.shortcuts import get_object_or_404
from django.utils import timezone
from rest_framework import status
from rest_framework.exceptions import ValidationError
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from quizzes.models import QuizPreset, QuizSession
from quizzes.serializers import (
    InProgressQuestionSerializer,
    QuizAnswerSerializer,
    QuizPresetSerializer,
    QuizSessionSummarySerializer,
    QuizStartSerializer,
    ReviewQuestionSerializer,
)
from quizzes.services.grader import (
    finalize_if_expired,
    save_quiz_answer,
    start_quiz_session,
    submit_quiz_session,
)


def _serialize_session_detail(session: QuizSession) -> dict:
    now_ts = timezone.now()
    questions = list(session.questions.select_related("item").order_by("position"))

    if session.status == QuizSession.Status.IN_PROGRESS:
        return {
            "id": session.id,
            "preset_code": session.preset_code,
            "preset_name": session.preset_name,
            "mode": session.mode,
            "status": session.status,
            "question_count": session.question_count,
            "positive_mark": session.positive_mark,
            "negative_mark": session.negative_mark,
            "seconds_per_question": session.seconds_per_question,
            "started_at": session.started_at,
            "deadline_at": session.deadline_at,
            "server_time": now_ts,
            "questions": InProgressQuestionSerializer(questions, many=True).data,
        }

    summary = QuizSessionSummarySerializer(session).data
    summary["server_time"] = now_ts
    summary["questions"] = ReviewQuestionSerializer(questions, many=True).data
    return summary


class QuizPresetListView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        presets = QuizPreset.objects.filter(is_active=True)
        return Response({"presets": QuizPresetSerializer(presets, many=True).data})


class QuizStartView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        serializer = QuizStartSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        preset = QuizPreset.objects.filter(
            code=data["preset_code"], is_active=True
        ).first()
        if preset is None:
            raise ValidationError({"preset_code": ["Invalid or inactive quiz preset."]})

        session = start_quiz_session(
            user=request.user,
            preset=preset,
            mode=data["mode"],
            question_count=data.get("question_count"),
            seconds_per_question=data.get("seconds_per_question"),
        )
        return Response(_serialize_session_detail(session), status=status.HTTP_201_CREATED)


class QuizDetailView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request, quiz_id: int) -> Response:
        session = get_object_or_404(QuizSession, pk=quiz_id, user=request.user)
        session = finalize_if_expired(session)
        return Response(_serialize_session_detail(session), status=status.HTTP_200_OK)


class QuizAnswerView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request, quiz_id: int) -> Response:
        session = get_object_or_404(QuizSession, pk=quiz_id, user=request.user)
        session = finalize_if_expired(session)
        serializer = QuizAnswerSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        question = save_quiz_answer(
            session=session,
            question_id=serializer.validated_data["question_id"],
            selected_index=serializer.validated_data["selected_index"],
            time_spent_ms=serializer.validated_data["time_spent_ms"],
        )
        return Response(
            {
                "question_id": question.id,
                "selected_index": question.selected_index,
                "time_spent_ms": question.time_spent_ms,
                "server_time": timezone.now(),
            },
            status=status.HTTP_200_OK,
        )


class QuizSubmitView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request, quiz_id: int) -> Response:
        session = get_object_or_404(QuizSession, pk=quiz_id, user=request.user)
        session = submit_quiz_session(session)
        return Response(_serialize_session_detail(session), status=status.HTTP_200_OK)


class QuizHistoryView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        try:
            page = max(1, int(request.query_params.get("page", "1")))
            page_size = max(1, min(50, int(request.query_params.get("page_size", "20"))))
        except ValueError as exc:
            raise ValidationError({"page": ["page and page_size must be integers."]}) from exc

        qs = QuizSession.objects.filter(user=request.user).order_by("-started_at")
        # Lazily finalize any expired in-progress sessions visible on the requested slice
        offset = (page - 1) * page_size
        total = qs.count()
        rows = [finalize_if_expired(s) for s in qs[offset : offset + page_size]]

        return Response(
            {
                "count": total,
                "page": page,
                "page_size": page_size,
                "results": QuizSessionSummarySerializer(rows, many=True).data,
            },
            status=status.HTTP_200_OK,
        )
