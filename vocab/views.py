from __future__ import annotations

from django.contrib.postgres.search import TrigramSimilarity
from django.core.exceptions import ValidationError as DjangoValidationError
from django.db.models import Case, Exists, IntegerField, Lookup, OuterRef, Prefetch, Q, TextField, Value, When
from django.shortcuts import get_object_or_404
from rest_framework import status
from rest_framework.exceptions import ValidationError
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from study.models import UserItemProgress
from study.serializers import PyqTagSerializer
from vocab.models import ItemPyqTag, VocabItem, WordList, learner_visible_vocab_q
from vocab.serializers import (
    VocabItemCreateSerializer,
    WordListCreateSerializer,
    WordListItemMutateSerializer,
)
from vocab.services.importer import make_vocab_slug


class _SearchTextILike(Lookup):
    """Emit PostgreSQL `lhs ILIKE pattern` so gin_trgm_ops indexes are used directly."""

    lookup_name = "ilike_contains"

    def as_sql(self, compiler, connection):
        lhs, lhs_params = self.process_lhs(compiler, connection)
        rhs, rhs_params = self.process_rhs(compiler, connection)
        escaped = []
        for param in rhs_params:
            s = str(param)
            s = s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            escaped.append(f"%{s}%")
        return f"{lhs} ILIKE {rhs}", [*lhs_params, *escaped]


TextField.register_lookup(_SearchTextILike)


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
        "content_source": item.content_source,
        "ai_exam_relevance": item.ai_exam_relevance,
        "ai_relevance_note": item.ai_relevance_note,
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
            VocabItem.objects.filter(learner_visible_vocab_q(), is_active=True)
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
            qs = qs.filter(
                Exists(
                    UserItemProgress.objects.filter(
                        item_id=OuterRef("pk"), user=request.user, is_bookmarked=True
                    )
                )
            )
        elif bookmarked is False:
            qs = qs.filter(
                ~Exists(
                    UserItemProgress.objects.filter(
                        item_id=OuterRef("pk"), user=request.user, is_bookmarked=True
                    )
                )
            )

        if leech is True:
            qs = qs.filter(
                Exists(
                    UserItemProgress.objects.filter(
                        item_id=OuterRef("pk"), user=request.user, is_leech=True
                    )
                )
            )
        elif leech is False:
            qs = qs.filter(
                ~Exists(
                    UserItemProgress.objects.filter(
                        item_id=OuterRef("pk"), user=request.user, is_leech=True
                    )
                )
            )

        if pyq:
            pyq_subq = ItemPyqTag.objects.filter(item_id=OuterRef("pk"))
            if pyq.isdigit():
                pyq_subq = pyq_subq.filter(year=int(pyq))
            else:
                pyq_subq = pyq_subq.filter(
                    Q(exam__icontains=pyq)
                    | Q(tier__icontains=pyq)
                    | Q(shift__icontains=pyq)
                )
            qs = qs.filter(Exists(pyq_subq))

        if q:
            q_low = q.lower()
            base_filtered_qs = qs
            substr_qs = (
                base_filtered_qs.filter(search_text__ilike_contains=q_low)
                .annotate(
                    headword_sim=TrigramSimilarity("headword", q),
                    search_sim=TrigramSimilarity("search_text", q_low),
                    rank_tier=Case(
                        When(headword__iexact=q, then=Value(0)),
                        When(headword__istartswith=q, then=Value(1)),
                        When(
                            Q(synonyms__contains=[q_low]) | Q(antonyms__contains=[q_low]),
                            then=Value(2),
                        ),
                        default=Value(3),
                        output_field=IntegerField(),
                    ),
                )
                .order_by("rank_tier", "-headword_sim", "-search_sim", "headword")
            )
            total = substr_qs.count()
            offset = (page - 1) * page_size
            items = list(substr_qs[offset : offset + page_size])

            # Only invoke trigram `%` typo fallback when indexed substring hits are sparse
            if len(q) >= 3 and total < page_size:
                substr_ids = {it.id for it in items} if page == 1 else set(
                    substr_qs.values_list("id", flat=True)[:200]
                )
                trgm_qs = (
                    base_filtered_qs.filter(headword__trigram_similar=q)
                    .exclude(id__in=substr_ids)
                    .annotate(
                        headword_sim=TrigramSimilarity("headword", q),
                        search_sim=TrigramSimilarity("search_text", q_low),
                    )
                    .order_by("-headword_sim", "-search_sim", "headword")
                )
                trgm_items = list(trgm_qs[: max(page_size, 20)])
                if page == 1:
                    combined = items + trgm_items
                    items = combined[:page_size]
                    total = total + len(trgm_items)
                else:
                    all_combined = list(substr_qs) + trgm_items
                    total = len(all_combined)
                    items = all_combined[offset : offset + page_size]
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
            content_source=VocabItem.ContentSource.USER_CUSTOM,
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
