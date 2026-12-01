from __future__ import annotations

import json

from django.http import HttpResponse
from django.utils import timezone
from rest_framework import status
from rest_framework.exceptions import ValidationError
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from analytics.services.overview import IST_TZ, build_analytics_overview
from analytics.services.portability import export_user_data, import_user_data


class AnalyticsOverviewView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        raw_days = request.query_params.get("days", "30").strip()
        try:
            days = int(raw_days)
        except ValueError as exc:
            raise ValidationError({"days": ["days must be 30, 90, or 365."]}) from exc

        if days not in {30, 90, 365}:
            raise ValidationError({"days": ["days must be 30, 90, or 365."]})

        payload = build_analytics_overview(request.user, days=days)
        return Response(payload, status=status.HTTP_200_OK)


class AnalyticsExportView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> HttpResponse:
        payload = export_user_data(request.user)
        today_str = timezone.now().astimezone(IST_TZ).strftime("%Y%m%d")
        response = HttpResponse(
            json.dumps(payload, indent=2, ensure_ascii=False),
            content_type="application/json; charset=utf-8",
            status=status.HTTP_200_OK,
        )
        response["Content-Disposition"] = (
            f'attachment; filename="lexisprint-export-{today_str}.json"'
        )
        return response


class AnalyticsImportView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request: Request) -> Response:
        result = import_user_data(request.user, request.data)
        return Response(result, status=status.HTTP_200_OK)
