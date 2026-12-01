from django.urls import path

from study.views import (
    StudyBookmarkToggleView,
    StudyLeechListView,
    StudyQueueView,
    StudyReviewView,
    StudySummaryView,
)

urlpatterns = [
    path("queue/", StudyQueueView.as_view(), name="study-queue"),
    path("review/", StudyReviewView.as_view(), name="study-review"),
    path("items/<int:item_id>/bookmark/", StudyBookmarkToggleView.as_view(), name="study-bookmark"),
    path("summary/", StudySummaryView.as_view(), name="study-summary"),
    path("leeches/", StudyLeechListView.as_view(), name="study-leeches"),
]
