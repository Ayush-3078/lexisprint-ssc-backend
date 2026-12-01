from django.urls import path

from vocab.views import VocabItemDetailView, VocabItemListView

urlpatterns = [
    path("items/", VocabItemListView.as_view(), name="vocab-item-list"),
    path("items/<int:item_id>/", VocabItemDetailView.as_view(), name="vocab-item-detail"),
]
