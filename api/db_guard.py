"""Safety guards ensuring synthetic-data scripts/commands never touch live databases."""
from __future__ import annotations

from django.conf import settings
from django.db import connection

ALLOWED_THROWAWAY_TOKENS = ("tmp", "test", "throwaway")


def is_throwaway_db_name(name: str | None) -> bool:
    """Return True only if *name* clearly identifies a temporary/test/throwaway database."""
    normalized = (name or "").strip().lower()
    if not normalized:
        return False
    return any(token in normalized for token in ALLOWED_THROWAWAY_TOKENS)


def assert_throwaway_pg_connection(conn, *, operation: str = "synthetic data write") -> str:
    """Verify a raw psycopg connection targets a tmp/test/throwaway database via current_database()."""
    with conn.cursor() as cur:
        cur.execute("SELECT current_database();")
        row = cur.fetchone()
    active_db = str(row[0]) if row else ""
    if not is_throwaway_db_name(active_db):
        raise RuntimeError(
            f"Refusing {operation}: active PostgreSQL database '{active_db}' does not contain "
            f"any of {ALLOWED_THROWAWAY_TOKENS}."
        )
    return active_db


def require_throwaway_database(operation: str = "synthetic data write") -> str:
    """Abort unless BOTH Django settings NAME and SQL current_database() contain tmp/test/throwaway."""
    configured_name = str(settings.DATABASES.get("default", {}).get("NAME") or "")
    if not is_throwaway_db_name(configured_name):
        raise RuntimeError(
            f"Refusing {operation}: configured database '{configured_name}' does not contain "
            f"any of {ALLOWED_THROWAWAY_TOKENS}."
        )
    with connection.cursor() as cur:
        cur.execute("SELECT current_database();")
        row = cur.fetchone()
    active_db = str(row[0]) if row else ""
    if not is_throwaway_db_name(active_db):
        raise RuntimeError(
            f"Refusing {operation}: live current_database() '{active_db}' does not contain "
            f"any of {ALLOWED_THROWAWAY_TOKENS}."
        )
    return active_db
