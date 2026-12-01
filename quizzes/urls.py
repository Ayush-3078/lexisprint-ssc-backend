from django.urls import path

from quizzes.views import (
    QuizAnswerView,
    QuizDetailView,
    QuizHistoryView,
    QuizPresetListView,
    QuizStartView,
    QuizSubmitView,
)

urlpatterns = [
    path("presets/", QuizPresetListView.as_view(), name="quiz-presets"),
    path("start/", QuizStartView.as_view(), name="quiz-start"),
    path("history/", QuizHistoryView.as_view(), name="quiz-history"),
    path("<int:quiz_id>/", QuizDetailView.as_view(), name="quiz-detail"),
    path("<int:quiz_id>/answer/", QuizAnswerView.as_view(), name="quiz-answer"),
    path("<int:quiz_id>/submit/", QuizSubmitView.as_view(), name="quiz-submit"),
]
