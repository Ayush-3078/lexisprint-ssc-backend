from __future__ import annotations

from django.shortcuts import get_object_or_404
from rest_framework import status
from rest_framework.exceptions import ValidationError
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from practice.constants import DEFAULT_BATCH_COUNT, VALID_TRACKS
from practice.models import PracticeProgress
from practice.serializers import (
    PracticeAnswerSerializer,
    PracticeNextSerializer,
    PracticeQuestionPromptSerializer,
)
from practice.services.grader import grade_practice_answer
from practice.services.selector import (
    build_practice_home,
    compute_track_summaries,
    generate_practice_batch,
)
from vocab.models import VocabItem


class PracticeHomeView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        return Response(build_practice_home(request.user), status=status.HTTP_200_OK)


class PracticeTracksView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        return Response(
            {"tracks": compute_track_summaries(request.user)},
            status=status.HTTP_200_OK,
        )


class PracticeNextView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        serializer = PracticeNextSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        questions = generate_practice_batch(
            user=request.user,
            track=data["track"],
            count=data.get("count", DEFAULT_BATCH_COUNT),
            exclude_ids=data.get("exclude_ids", []),
            mistakes_only=data.get("mistakes_only", False),
            variety=data.get("variety", False),
            list_id=data.get("list_id"),
        )
        return Response(
            {
                "track": data["track"],
                "questions": PracticeQuestionPromptSerializer(questions, many=True).data,
            },
            status=status.HTTP_200_OK,
        )


class PracticeAnswerView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        serializer = PracticeAnswerSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        result = grade_practice_answer(
            user=request.user,
            question_id=data["question_id"],
            selected_index=data["selected_index"],
            time_ms=data.get("time_ms", 0),
            combo=data.get("combo", 0),
        )
        return Response(result, status=status.HTTP_200_OK)


class PracticeMistakeListView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        try:
            page = max(1, int(request.query_params.get("page", "1")))
            page_size = max(1, min(50, int(request.query_params.get("page_size", "20"))))
        except ValueError as exc:
            raise ValidationError({"page": ["page and page_size must be integers."]}) from exc

        track = request.query_params.get("track", "").strip().lower()
        if track and track not in VALID_TRACKS:
            raise ValidationError({"track": [f"Invalid track '{track}'."]})

        qs = (
            PracticeProgress.objects.filter(
                user=request.user,
                in_mistake_bank=True,
                item__is_active=True,
            )
            .select_related("item")
            .order_by("-last_wrong_at", "-wrong_count", "id")
        )
        if track:
            qs = qs.filter(track=track)

        total = qs.count()
        offset = (page - 1) * page_size
        rows = list(qs[offset : offset + page_size])

        results = [
            {
                "item_id": r.item.id,
                "track": r.track,
                "headword": r.item.headword,
                "item_type": r.item.item_type,
                "emoji": r.item.emoji,
                "meaning": r.item.meaning,
                "simple_explanation": r.item.simple_explanation,
                "wrong_count": r.wrong_count,
                "correct_streak": r.correct_streak,
                "mastery_level": r.mastery_level,
                "last_wrong_at": r.last_wrong_at,
            }
            for r in rows
        ]
        return Response(
            {
                "count": total,
                "page": page,
                "page_size": page_size,
                "results": results,
            },
            status=status.HTTP_200_OK,
        )


class PracticeMistakeClearView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request, item_id: int) -> Response:
        item = get_object_or_404(VocabItem, pk=item_id)
        track = (
            request.query_params.get("track", "")
            or str(request.data.get("track", "") if isinstance(request.data, dict) else "")
        ).strip().lower()

        if track and track not in VALID_TRACKS:
            raise ValidationError({"track": [f"Invalid track '{track}'."]})

        qs = PracticeProgress.objects.filter(
            user=request.user,
            item=item,
            in_mistake_bank=True,
        )
        if track:
            qs = qs.filter(track=track)

        cleared_count = qs.update(in_mistake_bank=False)
        return Response(
            {
                "item_id": item.id,
                "track": track or "all",
                "cleared_count": cleared_count,
            },
            status=status.HTTP_200_OK,
        )
