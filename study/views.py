from django.shortcuts import get_object_or_404
from rest_framework import status
from rest_framework.exceptions import ValidationError
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from study.models import UserItemProgress
from study.serializers import PyqTagSerializer, ReviewSubmitSerializer
from study.services.fsrs_service import (
    build_queue,
    get_study_summary,
    reset_item_progress,
    review_item,
    toggle_bookmark,
)
from vocab.models import VocabItem


class StudyQueueView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        raw_limit = request.query_params.get("limit", "50")
        try:
            limit = int(raw_limit)
        except ValueError as exc:
            raise ValidationError({"limit": ["limit must be an integer."]}) from exc
        if limit < 1 or limit > 100:
            raise ValidationError({"limit": ["limit must be between 1 and 100."]})

        raw_mode = request.query_params.get("mode", "").strip().lower() or None
        if raw_mode is not None and raw_mode not in {"leech", "bookmarked", "weak"}:
            raise ValidationError({"mode": ["mode must be 'leech', 'bookmarked', or 'weak'."]})

        queue = build_queue(request.user, limit=limit, mode=raw_mode)

        serialized_cards = []
        for qc in queue.cards:
            item = qc.item
            serialized_cards.append(
                {
                    "id": item.id,
                    "item_type": item.item_type,
                    "headword": item.headword,
                    "meaning": item.meaning,
                    "hindi_gloss": item.hindi_gloss,
                    "synonyms": item.synonyms,
                    "antonyms": item.antonyms,
                    "example_sentence": item.example_sentence,
                    "mnemonic": item.mnemonic,
                    "difficulty": item.difficulty,
                    "pyq_tags": PyqTagSerializer(item.pyq_tags.all(), many=True).data,
                    "is_bookmarked": qc.is_bookmarked,
                    "is_new": qc.is_new,
                }
            )

        return Response(
            {
                "due_count": queue.due_count,
                "new_remaining_today": queue.new_remaining_today,
                "new_count": queue.new_count,
                "streak": {
                    "current": request.user.current_streak,
                    "longest": request.user.longest_streak,
                    "last_study_date": request.user.last_study_date,
                },
                "cards": serialized_cards,
            },
            status=status.HTTP_200_OK,
        )


class StudyReviewView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        serializer = ReviewSubmitSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        item = get_object_or_404(VocabItem, pk=serializer.validated_data["item_id"])
        result = review_item(
            user=request.user,
            item=item,
            rating=serializer.validated_data["rating"],
            reaction_ms=serializer.validated_data["reaction_ms"],
        )
        return Response(result, status=status.HTTP_200_OK)


class StudyBookmarkToggleView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request, item_id: int) -> Response:
        item = get_object_or_404(VocabItem, pk=item_id, is_active=True)
        is_bookmarked = toggle_bookmark(request.user, item)
        return Response(
            {"item_id": item.id, "is_bookmarked": is_bookmarked},
            status=status.HTTP_200_OK,
        )


class StudyItemResetView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request, item_id: int) -> Response:
        item = get_object_or_404(VocabItem, pk=item_id, is_active=True)
        reset_item_progress(request.user, item)
        return Response(
            {"item_id": item.id, "reset": True, "user_progress": None},
            status=status.HTTP_200_OK,
        )


class StudySummaryView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        summary = get_study_summary(request.user)
        return Response(summary, status=status.HTTP_200_OK)


class StudyLeechListView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        rows = (
            UserItemProgress.objects.filter(
                user=request.user,
                is_leech=True,
                item__is_active=True,
            )
            .select_related("item")
            .order_by("-lapses", "due", "id")
        )
        results = [
            {
                "item_id": row.item.id,
                "item_type": row.item.item_type,
                "headword": row.item.headword,
                "meaning": row.item.meaning,
                "hindi_gloss": row.item.hindi_gloss,
                "lapses": row.lapses,
                "reps": row.reps,
                "state": row.state,
                "state_label": row.get_state_display(),
                "due": row.due,
                "last_review": row.last_review,
                "is_bookmarked": row.is_bookmarked,
            }
            for row in rows
        ]
        return Response({"count": len(results), "results": results}, status=status.HTTP_200_OK)
