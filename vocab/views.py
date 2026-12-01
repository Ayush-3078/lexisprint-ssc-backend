from __future__ import annotations

from django.contrib.postgres.search import TrigramSimilarity
from django.core.exceptions import ValidationError as DjangoValidationError
from django.db.models import Case, F, Func, IntegerField, Prefetch, Q, TextField, Value, When
from django.shortcuts import get_object_or_404
from rest_framework import status
from rest_framework.exceptions import ValidationError
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from study.models import UserItemProgress
from study.serializers import PyqTagSerializer
from vocab.models import VocabItem, WordList
from vocab.serializers import (
    VocabItemCreateSerializer,
    WordListCreateSerializer,
    WordListItemMutateSerializer,
)
from vocab.services.importer import make_vocab_slug


def _serialize_user_progress(progress: UserItemProgress | None) -> dict | None:
    if progress is None:
        return None
    return {
        "is_bookmarked": progress.is_bookmarked,
        "is_leech": progress.is_leech,
        "state": progress.state,
        "state_label": progress.get_state_display(),
        "due": progress.due,
        "last_review": progress.last_review,
        "reps": progress.reps,
        "lapses": progress.lapses,
    }


def _serialize_vocab_item(item: VocabItem) -> dict:
    progress_list = getattr(item, "current_user_progress", [])
    progress = progress_list[0] if progress_list else None
    return {
        "id": item.id,
        "item_type": item.item_type,
        "headword": item.headword,
        "slug": item.slug,
        "phonetic": item.phonetic,
        "part_of_speech": item.part_of_speech,
        "meaning": item.meaning,
        "simple_explanation": item.simple_explanation,
        "hindi_gloss": item.hindi_gloss,
        "synonyms": item.synonyms,
        "antonyms": item.antonyms,
        "example_sentence": item.example_sentence,
        "example_sentences": item.example_sentences,
        "mnemonic": item.mnemonic,
        "usage_note": item.usage_note,
        "emoji": item.emoji,
        "difficulty": item.difficulty,
        "pyq_tags": PyqTagSerializer(item.pyq_tags.all(), many=True).data,
        "user_progress": _serialize_user_progress(progress),
    }


def _parse_bool_param(raw: str | None, param_name: str) -> bool | None:
    if raw is None or raw == "":
        return None
    low = raw.strip().lower()
    if low in {"true", "1", "yes"}:
        return True
    if low in {"false", "0", "no"}:
        return False
    raise ValidationError({param_name: [f"{param_name} must be true or false."]})


class VocabItemListView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        try:
            page = max(1, int(request.query_params.get("page", "1")))
            page_size = max(1, min(50, int(request.query_params.get("page_size", "20"))))
        except ValueError as exc:
            raise ValidationError({"page": ["page and page_size must be integers."]}) from exc

        q = request.query_params.get("q", "").strip()
        item_type = request.query_params.get("type", "").strip().lower()
        difficulty_raw = request.query_params.get("difficulty", "").strip()
        bookmarked = _parse_bool_param(request.query_params.get("bookmarked"), "bookmarked")
        leech = _parse_bool_param(request.query_params.get("leech"), "leech")
        pyq = request.query_params.get("pyq", "").strip()
        list_id_raw = request.query_params.get("list_id", "").strip()

        user_progress_prefetch = Prefetch(
            "user_progress",
            queryset=UserItemProgress.objects.filter(user=request.user),
            to_attr="current_user_progress",
        )

        qs = (
            VocabItem.objects.filter(is_active=True)
            .prefetch_related("pyq_tags", user_progress_prefetch)
        )

        if list_id_raw:
            try:
                list_id = int(list_id_raw)
            except ValueError as exc:
                raise ValidationError({"list_id": ["list_id must be an integer."]}) from exc
            word_list = get_object_or_404(WordList, pk=list_id, user=request.user)
            qs = qs.filter(word_lists=word_list)

        if item_type and item_type != "all":
            if item_type not in set(VocabItem.ItemType.values):
                raise ValidationError({"type": [f"Invalid item type '{item_type}'."]})
            qs = qs.filter(item_type=item_type)

        if difficulty_raw and difficulty_raw != "all":
            try:
                difficulty = int(difficulty_raw)
            except ValueError as exc:
                raise ValidationError({"difficulty": ["difficulty must be an integer 1-5."]}) from exc
            if difficulty < 1 or difficulty > 5:
                raise ValidationError({"difficulty": ["difficulty must be between 1 and 5."]})
            qs = qs.filter(difficulty=difficulty)

        if bookmarked is True:
            qs = qs.filter(user_progress__user=request.user, user_progress__is_bookmarked=True)
        elif bookmarked is False:
            qs = qs.exclude(user_progress__user=request.user, user_progress__is_bookmarked=True)

        if leech is True:
            qs = qs.filter(user_progress__user=request.user, user_progress__is_leech=True)
        elif leech is False:
            qs = qs.exclude(user_progress__user=request.user, user_progress__is_leech=True)

        if pyq:
            if pyq.isdigit():
                qs = qs.filter(pyq_tags__year=int(pyq)).distinct()
            else:
                qs = qs.filter(
                    Q(pyq_tags__exam__icontains=pyq)
                    | Q(pyq_tags__tier__icontains=pyq)
                    | Q(pyq_tags__shift__icontains=pyq)
                ).distinct()

        if q:
            qs = qs.annotate(
                synonyms_text=Func(
                    F("synonyms"),
                    Value(" "),
                    function="array_to_string",
                    output_field=TextField(),
                ),
                antonyms_text=Func(
                    F("antonyms"),
                    Value(" "),
                    function="array_to_string",
                    output_field=TextField(),
                ),
                headword_sim=TrigramSimilarity("headword", q),
                meaning_sim=TrigramSimilarity("meaning", q),
            )

            match_q = (
                Q(headword__icontains=q)
                | Q(meaning__icontains=q)
                | Q(hindi_gloss__icontains=q)
                | Q(synonyms_text__icontains=q)
                | Q(antonyms_text__icontains=q)
            )
            if len(q) >= 3:
                match_q = match_q | Q(headword_sim__gte=0.18) | Q(meaning_sim__gte=0.15)

            qs = qs.filter(match_q).annotate(
                rank_tier=Case(
                    When(headword__iexact=q, then=Value(0)),
                    When(headword__istartswith=q, then=Value(1)),
                    When(
                        Q(headword__icontains=q)
                        | Q(hindi_gloss__icontains=q)
                        | Q(synonyms_text__icontains=q)
                        | Q(antonyms_text__icontains=q),
                        then=Value(2),
                    ),
                    default=Value(3),
                    output_field=IntegerField(),
                )
            ).order_by("rank_tier", "-headword_sim", "-meaning_sim", "headword")
        else:
            qs = qs.order_by("headword", "id")

        total = qs.count()
        offset = (page - 1) * page_size
        items = list(qs[offset : offset + page_size])

        return Response(
            {
                "count": total,
                "page": page,
                "page_size": page_size,
                "results": [_serialize_vocab_item(it) for it in items],
            },
            status=status.HTTP_200_OK,
        )

    def post(self, request: Request) -> Response:
        serializer = VocabItemCreateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        slug = make_vocab_slug(data["headword"], data["item_type"])
        if not slug:
            raise ValidationError({"headword": ["Headword must contain valid characters."]})
        if VocabItem.objects.filter(slug=slug).exists():
            raise ValidationError(
                {"headword": ["This word already exists in that category."]}
            )

        sentences = data["example_sentences"]
        item = VocabItem(
            item_type=data["item_type"],
            headword=data["headword"],
            slug=slug,
            part_of_speech=data["part_of_speech"],
            meaning=data["meaning"],
            simple_explanation=data["simple_explanation"],
            hindi_gloss=data["hindi_gloss"],
            synonyms=data["synonyms"],
            antonyms=data["antonyms"],
            example_sentence=sentences[0] if sentences else "",
            example_sentences=sentences,
            mnemonic=data["mnemonic"],
            usage_note=data["usage_note"],
            emoji=data["emoji"],
            difficulty=data["difficulty"],
            is_active=True,
        )
        try:
            item.full_clean()
        except DjangoValidationError as exc:
            raise ValidationError(exc.message_dict) from exc
        item.save()
        item.current_user_progress = []
        return Response(_serialize_vocab_item(item), status=status.HTTP_201_CREATED)


class VocabItemDetailView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request, item_id: int) -> Response:
        user_progress_prefetch = Prefetch(
            "user_progress",
            queryset=UserItemProgress.objects.filter(user=request.user),
            to_attr="current_user_progress",
        )
        item = get_object_or_404(
            VocabItem.objects.filter(is_active=True).prefetch_related(
                "pyq_tags", user_progress_prefetch
            ),
            pk=item_id,
        )

        # Related items sharing any synonym or antonym term
        terms = list({*(item.synonyms or []), *(item.antonyms or [])})
        related_data = []
        if terms:
            related_qs = (
                VocabItem.objects.filter(is_active=True)
                .exclude(pk=item.id)
                .filter(Q(synonyms__overlap=terms) | Q(antonyms__overlap=terms))
                .order_by("headword")[:8]
            )
            related_data = [
                {
                    "id": rel.id,
                    "item_type": rel.item_type,
                    "headword": rel.headword,
                    "meaning": rel.meaning,
                }
                for rel in related_qs
            ]

        payload = _serialize_vocab_item(item)
        payload["related_items"] = related_data
        return Response(payload, status=status.HTTP_200_OK)


def _serialize_word_list(wl: WordList) -> dict:
    item_ids = list(wl.items.filter(is_active=True).values_list("id", flat=True))
    return {
        "id": wl.id,
        "name": wl.name,
        "description": wl.description,
        "item_count": len(item_ids),
        "item_ids": item_ids,
        "created_at": wl.created_at,
        "updated_at": wl.updated_at,
    }


class WordListCollectionView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        lists = WordList.objects.filter(user=request.user).prefetch_related("items")
        return Response(
            {"results": [_serialize_word_list(wl) for wl in lists]},
            status=status.HTTP_200_OK,
        )

    def post(self, request: Request) -> Response:
        serializer = WordListCreateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        name = serializer.validated_data["name"].strip()
        if WordList.objects.filter(user=request.user, name__iexact=name).exists():
            raise ValidationError({"name": ["You already have a word list with this name."]})

        wl = WordList.objects.create(
            user=request.user,
            name=name,
            description=serializer.validated_data["description"].strip(),
        )
        return Response(_serialize_word_list(wl), status=status.HTTP_201_CREATED)


class WordListDetailView(APIView):
    permission_classes = [IsAuthenticated]

    def delete(self, request: Request, list_id: int) -> Response:
        wl = get_object_or_404(WordList, pk=list_id, user=request.user)
        wl.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class WordListItemsView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request, list_id: int) -> Response:
        wl = get_object_or_404(WordList, pk=list_id, user=request.user)
        serializer = WordListItemMutateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        item = get_object_or_404(
            VocabItem, pk=serializer.validated_data["item_id"], is_active=True
        )
        action = serializer.validated_data["action"]
        exists = wl.items.filter(pk=item.pk).exists()
        if action == "add" or (action == "toggle" and not exists):
            wl.items.add(item)
        elif action == "remove" or (action == "toggle" and exists):
            wl.items.remove(item)
        wl.save(update_fields=["updated_at"])
        return Response(_serialize_word_list(wl), status=status.HTTP_200_OK)
