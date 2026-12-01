import pytest
from django.core.cache import cache


@pytest.fixture(autouse=True)
def clear_throttle_cache():
    """Keep DRF rate-limit buckets isolated across tests."""
    cache.clear()
    yield
    cache.clear()
