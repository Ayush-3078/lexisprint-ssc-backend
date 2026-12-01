import pytest
from django.db import IntegrityError, transaction

from accounts.models import User
from study.models import ReviewLog, UserItemProgress
from vocab.models import ItemPyqTag, VocabItem


@pytest.mark.django_db
class TestModelConstraints:
    def test_duplicate_vocab_slug_rejected(self):
        VocabItem.objects.create(
            item_type=VocabItem.ItemType.SYNONYM,
            headword="Obdurate",
            slug="obdurate",
            meaning="Stubbornly refusing to change.",
            difficulty=2,
        )
        with pytest.raises(IntegrityError):
            with transaction.atomic():
                VocabItem.objects.create(
                    item_type=VocabItem.ItemType.SYNONYM,
                    headword="Obdurate Copy",
                    slug="obdurate",
                    meaning="Duplicate slug test.",
                    difficulty=2,
                )

    def test_vocab_difficulty_out_of_range_rejected_by_db(self):
        with pytest.raises(IntegrityError):
            with transaction.atomic():
                VocabItem.objects.create(
                    item_type=VocabItem.ItemType.ANTONYM,
                    headword="Ephemeral",
                    slug="ephemeral",
                    meaning="Lasting for a very short time.",
                    difficulty=6,
                )

    def test_duplicate_pyq_tag_rejected(self):
        item = VocabItem.objects.create(
            item_type=VocabItem.ItemType.IDIOM,
            headword="Spill the beans",
            slug="spill-the-beans",
            meaning="Reveal a secret.",
            difficulty=1,
        )
        ItemPyqTag.objects.create(
            item=item,
            exam="SSC CGL",
            year=2023,
            tier="Tier-1",
            shift="14 Jul Shift-2",
        )
        with pytest.raises(IntegrityError):
            with transaction.atomic():
                ItemPyqTag.objects.create(
                    item=item,
                    exam="SSC CGL",
                    year=2023,
                    tier="Tier-1",
                    shift="14 Jul Shift-2",
                )

    def test_duplicate_user_item_progress_rejected(self):
        user = User.objects.create_user(email="learner@example.com", password="StrongSSC!Password9")
        item = VocabItem.objects.create(
            item_type=VocabItem.ItemType.SYNONYM,
            headword="Tenacious",
            slug="tenacious",
            meaning="Holding fast; persistent.",
            difficulty=2,
        )
        UserItemProgress.objects.create(user=user, item=item)
        with pytest.raises(IntegrityError):
            with transaction.atomic():
                UserItemProgress.objects.create(user=user, item=item)

    def test_review_log_rating_range_constraint(self):
        user = User.objects.create_user(email="reviewer@example.com", password="StrongSSC!Password9")
        item = VocabItem.objects.create(
            item_type=VocabItem.ItemType.SYNONYM,
            headword="Lucid",
            slug="lucid",
            meaning="Clear and easy to understand.",
            difficulty=1,
        )
        with pytest.raises(IntegrityError):
            with transaction.atomic():
                ReviewLog.objects.create(
                    user=user,
                    item=item,
                    rating=5,
                    reaction_ms=1200,
                    state_before=1,
                    state_after=2,
                    scheduled_days=1,
                )
