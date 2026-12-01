-- Manual fallback SQL for pgAdmin 4 (run as PostgreSQL superuser, e.g. 'postgres').
-- Replace CHANGE_ME_APP_DB_PASSWORD with your real password before running.

-- PART 1: Run connected to the 'postgres' database
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'lexi_user') THEN
        CREATE ROLE lexi_user WITH LOGIN PASSWORD 'CHANGE_ME_APP_DB_PASSWORD' CREATEDB;
    ELSE
        ALTER ROLE lexi_user WITH LOGIN PASSWORD 'CHANGE_ME_APP_DB_PASSWORD' CREATEDB;
    END IF;
END
$$;

ALTER ROLE lexi_user SET client_encoding TO 'utf8';
ALTER ROLE lexi_user SET timezone TO 'UTC';

-- PostgreSQL cannot run CREATE DATABASE inside a DO block/transaction.
-- Run this statement once on its own if 'lexisprint_ssc' does not exist yet:
CREATE DATABASE lexisprint_ssc OWNER lexi_user;

-- PART 2: Switch pgAdmin connection to 'lexisprint_ssc' and run:
CREATE EXTENSION IF NOT EXISTS pg_trgm;
GRANT ALL ON SCHEMA public TO lexi_user;
