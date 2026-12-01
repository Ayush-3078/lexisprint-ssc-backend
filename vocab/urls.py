from django.urls import path

from vocab.views import (
    VocabItemDetailView,
    VocabItemListView,
    WordListCollectionView,
    WordListDetailView,
    WordListItemsView,
)

urlpatterns = [
    path("items/", VocabItemListView.as_view(), name="vocab-item-list"),
    path("items/<int:item_id>/", VocabItemDetailView.as_view(), name="vocab-item-detail"),
    path("lists/", WordListCollectionView.as_view(), name="vocab-list-collection"),
    path("lists/<int:list_id>/", WordListDetailView.as_view(), name="vocab-list-detail"),
    path("lists/<int:list_id>/items/", WordListItemsView.as_view(), name="vocab-list-items"),
]
