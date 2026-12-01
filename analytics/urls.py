from django.urls import path

from analytics.views import (
    AnalyticsExportView,
    AnalyticsImportView,
    AnalyticsOverviewView,
)

urlpatterns = [
    path("overview/", AnalyticsOverviewView.as_view(), name="analytics-overview"),
    path("export/", AnalyticsExportView.as_view(), name="analytics-export"),
    path("import/", AnalyticsImportView.as_view(), name="analytics-import"),
]
