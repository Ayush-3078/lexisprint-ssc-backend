import logging

from django.db import DatabaseError, connection
from rest_framework import status
from rest_framework.decorators import api_view, authentication_classes, permission_classes
from rest_framework.permissions import AllowAny
from rest_framework.request import Request
from rest_framework.response import Response

logger = logging.getLogger(__name__)


@api_view(["GET"])
@authentication_classes([])
@permission_classes([AllowAny])
def health_check(request: Request) -> Response:
    """Verify PostgreSQL connectivity with a lightweight SELECT 1 query."""
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            cursor.fetchone()
        return Response({"status": "ok", "db": "up"}, status=status.HTTP_200_OK)
    except DatabaseError as exc:
        logger.exception("Database health check failed: %s", exc)
        return Response(
            {"status": "error", "db": "down"},
            status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )
