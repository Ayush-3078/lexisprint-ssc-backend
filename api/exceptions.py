from __future__ import annotations

from typing import Any

from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import exception_handler


def custom_exception_handler(exc: Exception, context: dict[str, Any]) -> Response | None:
    """Normalize DRF error responses to {'error': {'code', 'message', 'details'}}."""
    response = exception_handler(exc, context)
    if response is None:
        return None

    data = response.data
    code = getattr(exc, "default_code", "error")
    message = "Request failed."
    details: Any = None

    if isinstance(data, dict):
        if "detail" in data:
            detail_val = data["detail"]
            code = getattr(detail_val, "code", code)
            message = str(detail_val)
        else:
            code = "validation_error" if response.status_code == status.HTTP_400_BAD_REQUEST else str(code)
            message = "Validation failed." if code == "validation_error" else "Request failed."
            details = data
    elif isinstance(data, list):
        message = str(data[0]) if data else message
        details = data
    else:
        message = str(data)

    response.data = {
        "error": {
            "code": str(code),
            "message": message,
            "details": details,
        }
    }
    return response
