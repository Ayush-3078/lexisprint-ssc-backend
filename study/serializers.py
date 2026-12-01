from rest_framework import serializers

from vocab.models import ItemPyqTag


class PyqTagSerializer(serializers.ModelSerializer):
    class Meta:
        model = ItemPyqTag
        fields = ["exam", "year", "tier", "shift", "asked_as"]


class ReviewSubmitSerializer(serializers.Serializer):
    item_id = serializers.IntegerField(min_value=1)
    rating = serializers.IntegerField(min_value=1, max_value=4)
    reaction_ms = serializers.IntegerField(default=0)
