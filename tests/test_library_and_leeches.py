import pytest
from django.utils import timezone
from rest_framework.test import APIClient

from accounts.models import User
from study.models import UserItemProgress
from vocab.models import ItemPyqTag, VocabItem


def _seed_library_items():
    obdurate = VocabItem.objects.create(
        item_type="synonym",
        headword="Obdurate",
        slug="obdurate-synonym",
        meaning="Stubbornly refusing to change.",
        hindi_gloss="ज़िद्दी / हठी",
        synonyms=["adamant", "inflexible"],
        antonyms=["compliant", "yielding"],
        example_sentence="The obdurate manager refused.",
        difficulty=3,
    )
    ItemPyqTag.objects.create(item=obdurate, exam="SSC CGL", year=2023, tier="Tier-2", shift="")

    obsolete = VocabItem.objects.create(
        item_type="antonym",
        headword="Obsolete",
        slug="obsolete-antonym",
        meaning="Out of date; no longer used.",
        hindi_gloss="अप्रचलित",
        synonyms=["outdated", "archaic"],
        antonyms=["modern", "current"],
        example_sentence="Floppy disks are obsolete.",
        difficulty=2,
    )

    adamant_twin = VocabItem.objects.create(
        item_type="synonym",
        headword="Intransigent",
        slug="intransigent-synonym",
        meaning="Unwilling to change one's views.",
        hindi_gloss="हठी",
        synonyms=["adamant", "unyielding"],
        antonyms=["flexible"],
        example_sentence="An intransigent stance.",
        difficulty=4,
    )

    idiom = VocabItem.objects.create(
        item_type="idiom",
        headword="Bite the bullet",
        slug="bite-the-bullet-idiom",
        meaning="Face something painful with courage.",
        hindi_gloss="कठिन परिस्थिति का सामना करना",
        synonyms=[],
        antonyms=[],
        example_sentence="Bite the bullet and begin.",
        difficulty=1,
    )
    return obdurate, obsolete, adamant_twin, idiom


@pytest.mark.django_db
class TestLibraryAndLeechRehab:
    def test_library_search_ranking_hindi_typo_special_chars_and_bounded_queries(
        self, django_assert_max_num_queries
    ):
        user = User.objects.create_user(email="lib@example.com", password="StrongSSC!Password9")
        obdurate, obsolete, adamant_twin, _idiom = _seed_library_items()

        UserItemProgress.objects.create(
            user=user,
            item=obdurate,
            is_bookmarked=True,
            is_leech=True,
            lapses=4,
            last_review=timezone.now(),
        )

        client = APIClient()
        client.force_authenticate(user=user)

        # Prefix match ranks Obdurate and Obsolete cleanly; query count bounded
        with django_assert_max_num_queries(8):
            prefix_resp = client.get("/api/vocab/items/?q=obd")
        assert prefix_resp.status_code == 200
        assert prefix_resp.json()["results"][0]["headword"] == "Obdurate"
        assert prefix_resp.json()["results"][0]["user_progress"]["is_leech"] is True

        # Typo trigram match ("obdurte" -> "Obdurate")
        typo_resp = client.get("/api/vocab/items/?q=obdurte")
        assert typo_resp.status_code == 200
        assert any(r["headword"] == "Obdurate" for r in typo_resp.json()["results"])

        # Devanagari Hindi gloss search
        hindi_resp = client.get("/api/vocab/items/?q=ज़िद्दी")
        assert hindi_resp.status_code == 200
        assert [r["headword"] for r in hindi_resp.json()["results"]] == ["Obdurate"]

        # Special characters do not crash
        special_resp = client.get("/api/vocab/items/?q=%_()['\"")
        assert special_resp.status_code == 200

        # Combined AND filters: type + leech + pyq
        filtered = client.get("/api/vocab/items/?type=synonym&leech=true&pyq=2023")
        assert filtered.status_code == 200
        assert filtered.json()["count"] == 1
        assert filtered.json()["results"][0]["id"] == obdurate.id

        # Detail includes related items sharing synonym 'adamant'
        detail = client.get(f"/api/vocab/items/{obdurate.id}/")
        assert detail.status_code == 200
        related_ids = [r["id"] for r in detail.json()["related_items"]]
        assert adamant_twin.id in related_ids
        assert obsolete.id not in related_ids

    def test_leech_and_bookmarked_study_queue_modes_and_leeches_list(self):
        user = User.objects.create_user(email="rehab@example.com", password="StrongSSC!Password9")
        user.preference.daily_new_limit = 5
        user.preference.save()

        obdurate, obsolete, _twin, idiom = _seed_library_items()

        # Bookmarked unseen item (last_review=None) + Leech item not yet due
        UserItemProgress.objects.create(
            user=user,
            item=idiom,
            is_bookmarked=True,
            is_leech=False,
        )
        UserItemProgress.objects.create(
            user=user,
            item=obdurate,
            is_leech=True,
            lapses=3,
            due=timezone.now() + timezone.timedelta(days=5),
            last_review=timezone.now(),
        )
        UserItemProgress.objects.create(
            user=user,
            item=obsolete,
            is_leech=False,
            is_bookmarked=False,
            due=timezone.now() + timezone.timedelta(days=5),
            last_review=timezone.now(),
        )

        client = APIClient()
        client.force_authenticate(user=user)

        leech_q = client.get("/api/study/queue/?mode=leech")
        assert leech_q.status_code == 200
        assert [c["id"] for c in leech_q.json()["cards"]] == [obdurate.id]

        bm_q = client.get("/api/study/queue/?mode=bookmarked")
        assert bm_q.status_code == 200
        assert [c["id"] for c in bm_q.json()["cards"]] == [idiom.id]

        leeches_list = client.get("/api/study/leeches/")
        assert leeches_list.status_code == 200
        assert leeches_list.json()["count"] == 1
        assert leeches_list.json()["results"][0]["headword"] == "Obdurate"
        assert leeches_list.json()["results"][0]["lapses"] == 3

    def test_library_ranking_exact_prefix_substring_trigram_and_all_filters(
        self, django_assert_max_num_queries
    ):
        user = User.objects.create_user(email="rank@example.com", password="StrongSSC!Password9")
        exact = VocabItem.objects.create(
            item_type="synonym",
            headword="Lucid",
            slug="lucid-syn",
            meaning="Clear and easy to understand.",
            synonyms=["clear", "transparent"],
            antonyms=["obscure"],
            example_sentence="A lucid explanation.",
            difficulty=2,
        )
        prefix = VocabItem.objects.create(
            item_type="synonym",
            headword="Lucidity",
            slug="lucidity-syn",
            meaning="Clarity of expression.",
            synonyms=["clarity"],
            antonyms=["confusion"],
            example_sentence="Write with lucidity.",
            difficulty=4,
        )
        substr = VocabItem.objects.create(
            item_type="antonym",
            headword="Pellucid",
            slug="pellucid-ant",
            meaning="Translucently clear.",
            synonyms=["lucid", "limpid"],
            antonyms=["muddy"],
            example_sentence="Pellucid water.",
            difficulty=5,
        )
        typo = VocabItem.objects.create(
            item_type="synonym",
            headword="Lucidness",
            slug="lucidness-syn",
            meaning="Quality of being easy to follow.",
            synonyms=["brightness"],
            antonyms=["darkness"],
            example_sentence="Lucidness helps.",
            difficulty=3,
        )
        ItemPyqTag.objects.create(item=exact, exam="SSC CGL", year=2022, tier="Tier-1")
        ItemPyqTag.objects.create(item=exact, exam="SSC CGL", year=2022, tier="Tier-2")
        UserItemProgress.objects.create(user=user, item=exact, is_bookmarked=True, is_leech=False)
        UserItemProgress.objects.create(user=user, item=substr, is_bookmarked=False, is_leech=True, lapses=3)

        client = APIClient()
        client.force_authenticate(user=user)

        with django_assert_max_num_queries(8):
            resp = client.get("/api/vocab/items/?q=lucid")
        assert resp.status_code == 200
        headwords = [r["headword"] for r in resp.json()["results"]]
        assert headwords[0] == "Lucid"
        assert headwords[1] in {"Lucidity", "Lucidness"}
        assert headwords.index("Lucid") < headwords.index("Lucidity") < headwords.index("Pellucid")

        # q + duplicate-year PYQ filter combined
        combo = client.get("/api/vocab/items/?q=lucid&pyq=2022&bookmarked=true&difficulty=2")
        assert combo.status_code == 200
        assert combo.json()["count"] == 1
        assert combo.json()["results"][0]["id"] == exact.id

        # Negated filters + type filter
        non_leech_ant = client.get("/api/vocab/items/?type=antonym&leech=false&bookmarked=false")
        assert non_leech_ant.status_code == 200
        assert non_leech_ant.json()["count"] == 0
        leech_ant = client.get("/api/vocab/items/?type=antonym&leech=true")
        assert leech_ant.status_code == 200
        assert [r["id"] for r in leech_ant.json()["results"]] == [substr.id]

        # Trigram typo still finds Lucid / typo family cleanly
        assert client.get("/api/vocab/items/?q=lucd").status_code == 200
        assert typo.id in {r["id"] for r in resp.json()["results"]}
