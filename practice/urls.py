from django.urls import path

from practice.views import (
    PracticeAnswerView,
    PracticeHomeView,
    PracticeMistakeClearView,
    PracticeMistakeListView,
    PracticeNextView,
    PracticeTracksView,
)

urlpatterns = [
    path("home/", PracticeHomeView.as_view(), name="practice-home"),
    path("tracks/", PracticeTracksView.as_view(), name="practice-tracks"),
    path("next/", PracticeNextView.as_view(), name="practice-next"),
    path("answer/", PracticeAnswerView.as_view(), name="practice-answer"),
    path("mistakes/", PracticeMistakeListView.as_view(), name="practice-mistakes"),
    path(
        "mistakes/<int:item_id>/clear/",
        PracticeMistakeClearView.as_view(),
        name="practice-mistake-clear",
    ),
]
