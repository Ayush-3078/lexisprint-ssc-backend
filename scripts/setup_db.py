"""Idempotent PostgreSQL setup script for LexiSprint SSC.

Connects as the PostgreSQL superuser using backend/.env credentials and:
1. Creates (or updates) the application role with CREATEDB (required for pytest-django).
2. Sets client_encoding=utf8 and timezone=UTC on the role.
3. Creates the application database owned by the application role if missing.
4. Enables the pg_trgm extension and grants schema public privileges inside the database.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    import psycopg
    from psycopg import sql
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing 'psycopg'. Activate backend/venv and run 'pip install -r requirements.txt' first."
    ) from exc

try:
    from dotenv import load_dotenv
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing 'python-dotenv'. Activate backend/venv and run 'pip install -r requirements.txt' first."
    ) from exc


BACKEND_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BACKEND_DIR / ".env"


def require_env(name: str) -> str:
    """Return a non-empty, non-placeholder environment variable."""
    value = os.getenv(name, "").strip()
    if not value or value.startswith("CHANGE_ME_"):
        raise SystemExit(
            f"Environment variable '{name}' is missing or still set to a placeholder in {ENV_PATH}."
        )
    return value


def main() -> int:
    if not ENV_PATH.exists():
        raise SystemExit(f"Could not find {ENV_PATH}. Copy .env.example to .env and fill it in.")

    load_dotenv(ENV_PATH)

    admin_user = require_env("PG_ADMIN_USER")
    admin_password = require_env("PG_ADMIN_PASSWORD")
    db_name = require_env("DB_NAME")
    db_user = require_env("DB_USER")
    db_password = require_env("DB_PASSWORD")
    db_host = os.getenv("DB_HOST", "localhost").strip() or "localhost"
    db_port = int(os.getenv("DB_PORT", "5432").strip() or "5432")

    # Step 1: Connect to maintenance DB ('postgres') to manage role and database.
    with psycopg.connect(
        dbname="postgres",
        user=admin_user,
        password=admin_password,
        host=db_host,
        port=db_port,
        autocommit=True,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (db_user,))
            role_exists = cur.fetchone() is not None

            if not role_exists:
                cur.execute(
                    sql.SQL("CREATE ROLE {} WITH LOGIN PASSWORD {} CREATEDB").format(
                        sql.Identifier(db_user),
                        sql.Literal(db_password),
                    )
                )
                print(f"[OK] Created role '{db_user}' with CREATEDB.")
            else:
                cur.execute(
                    sql.SQL("ALTER ROLE {} WITH LOGIN PASSWORD {} CREATEDB").format(
                        sql.Identifier(db_user),
                        sql.Literal(db_password),
                    )
                )
                print(f"[OK] Role '{db_user}' already exists (password & CREATEDB ensured).")

            cur.execute(
                sql.SQL("ALTER ROLE {} SET client_encoding TO 'utf8'").format(
                    sql.Identifier(db_user)
                )
            )
            cur.execute(
                sql.SQL("ALTER ROLE {} SET timezone TO 'UTC'").format(
                    sql.Identifier(db_user)
                )
            )
            print(f"[OK] Configured client_encoding=utf8 and timezone=UTC on '{db_user}'.")

            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (db_name,))
            db_exists = cur.fetchone() is not None

            if not db_exists:
                cur.execute(
                    sql.SQL("CREATE DATABASE {} OWNER {}").format(
                        sql.Identifier(db_name),
                        sql.Identifier(db_user),
                    )
                )
                print(f"[OK] Created database '{db_name}' owned by '{db_user}'.")
            else:
                print(f"[OK] Database '{db_name}' already exists (skipped creation).")

    # Step 2: Connect directly to target database to enable pg_trgm and grant schema public.
    with psycopg.connect(
        dbname=db_name,
        user=admin_user,
        password=admin_password,
        host=db_host,
        port=db_port,
        autocommit=True,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
            cur.execute(
                sql.SQL("GRANT ALL ON SCHEMA public TO {}").format(sql.Identifier(db_user))
            )
            print(f"[OK] Enabled pg_trgm and granted ALL on schema public to '{db_user}' in '{db_name}'.")

    print("Database setup complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
