from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/auth/", include("accounts.urls")),
    path("api/study/", include("study.urls")),
    path("api/quiz/", include("quizzes.urls")),
    path("api/vocab/", include("vocab.urls")),
    path("api/analytics/", include("analytics.urls")),
    path("api/practice/", include("practice.urls")),
    path("api/", include("api.urls")),
]
