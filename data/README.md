# LexiSprint SSC — Vocabulary Data Schema & Import Guide

Use `python manage.py import_vocab <path> [--dry-run] [--format json|csv] [--strict]` to validate and idempotently upsert vocabulary and idiom items into PostgreSQL.

## Fields Reference

| Field | Required | Type (JSON) | CSV Representation | Rules |
| :--- | :--- | :--- | :--- | :--- |
| `item_type` | Yes | `string` | `string` | `synonym`, `antonym`, `idiom` (or reserved `ows`, `confused`, `spelling`) |
| `headword` | Yes | `string` | `string` | Trimmed, non-empty; cannot appear in its own `synonyms` or `antonyms` |
| `meaning` | Yes | `string` | `string` | Trimmed, minimum 5 characters |
| `hindi_gloss` | No | `string` | `string` | Optional Hindi/Hinglish gloss (defaults to `""`) |
| `synonyms` | No* | `string[]` | `a\|b\|c` | Pipe-delimited in CSV; no empty strings or duplicates; no overlap with `antonyms` |
| `antonyms` | No* | `string[]` | `a\|b\|c` | Pipe-delimited in CSV; may be empty for idioms |
| `example_sentence` | Yes | `string` | `string` | Trimmed, non-empty |
| `mnemonic` | No | `string` | `string` | Optional memory hook |
| `difficulty` | Yes | `int` | `int` | Integer from `1` (easy) to `5` (hard) |
| `pyq_tags` | No | `object[]` | JSON array string | Each tag: `{"exam": "SSC CGL", "year": 2023, "tier": "Tier-2", "shift": "..."}` |

## Idempotency & Slug Generation
- Slugs are auto-generated as `slugify(f"{headword}-{item_type}")` (lowercase, hyphenated).
- Re-importing the same file updates changed records and leaves identical records untouched (`created / updated / unchanged / rejected`).
- Pass `--dry-run` to validate and preview counts without modifying PostgreSQL.
- Pass `--strict` to abort the entire import transaction if any row is rejected.
