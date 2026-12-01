import pytest
from django.db import OperationalError, connection
from rest_framework.test import APIClient


@pytest.mark.django_db
def test_health_endpoint_ok():
    client = APIClient()
    response = client.get("/api/health/")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "db": "up"}


def test_health_endpoint_db_down(monkeypatch):
    def broken_cursor():
        raise OperationalError("connection refused")

    monkeypatch.setattr(connection, "cursor", broken_cursor)
    client = APIClient()
    response = client.get("/api/health/")

    assert response.status_code == 503
    assert response.json() == {"status": "error", "db": "down"}
