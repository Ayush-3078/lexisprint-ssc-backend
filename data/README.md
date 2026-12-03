# LexiSprint SSC — Vocabulary Data Schema & Import Guide

Use `python manage.py import_vocab <path> [--dry-run] [--format json|csv] [--strict]` to validate and idempotently upsert vocabulary, One-Word Substitution (`ows`), and idiom items into PostgreSQL.

## Fields Reference

| Field | Required | Type (JSON) | CSV Representation | Rules |
| :--- | :--- | :--- | :--- | :--- |
| `item_type` | Yes | `string` | `string` | `synonym`, `antonym`, `ows`, `idiom` (or reserved `confused`, `spelling`) |
| `headword` | Yes | `string` | `string` | Trimmed, non-empty; for `ows`, the single word (e.g. `Bibliophile`); cannot appear in own `synonyms`/`antonyms` |
| `meaning` | Yes | `string` | `string` | Trimmed, minimum 5 chars; for `ows`, the phrase replaced (e.g. `A person who loves or collects books`) |
| `simple_explanation` | No | `string` | `string` | Beginner-friendly 1–2 sentence explanation |
| `hindi_gloss` | No | `string` | `string` | Optional Hindi/Hinglish gloss (defaults to `""`) |
| `synonyms` | No | `string[]` | `a\|b\|c` | Optional (especially for `ows` / `idiom`); no duplicates or overlap with `antonyms` |
| `antonyms` | No | `string[]` | `a\|b\|c` | Optional (especially for `ows` / `idiom`); no duplicates or overlap with `synonyms` |
| `example_sentence` | No | `string` | `string` | Legacy primary sentence; synced automatically with `example_sentences[0]` |
| `example_sentences` | No | `string[]` | `a\|b\|c` | Up to 4 sentences (may be empty); each must contain `headword` (case-insensitive + `-s/-ed/-ing` inflections; warns instead of rejecting for `idiom`) |
| `mnemonic` | No | `string` | `string` | Optional memory hook |
| `usage_note` | No | `string` | `string` | Grammar/register/exam trap note |
| `emoji` | No | `string` | `string` | Short visual cue (`<= 4` characters) |
| `part_of_speech` | No | `string` | `string` | e.g. `adjective`, `noun`, `verb` |
| `frequency_score` | No | `int` | `int` | Non-negative exam frequency score (default `50`) |
| `difficulty` | Yes | `int` | `int` | Integer from `1` (easy) to `5` (hard) |
| `content_source` | No | `string` | `string` | `curated` (default), `llm_promoted`, or `user_custom` |
| `ai_exam_relevance` | No | `string` | `string` | `unassessed` (default), `high`, `medium`, or `low` |
| `ai_relevance_note` | No | `string` | `string` | Short AI estimate rationale (`<= 240` chars, never cites exam years/shifts/PYQs) |
| `pyq_tags` | No | `object[]` | JSON array string | Each tag: `{"exam": "SSC CGL", "year": 2023, "tier": "Tier-2", "shift": "..."}` |

## Practice Mastery, Mistake Bank, XP & Level Rules

- **Mastery (`0`–`4`):** Wrong answer sets `in_mistake_bank = true`, `correct_streak = 0`, `mastery_level = max(0, mastery_level - 1)`. Correct answer increments `correct_streak`, bumps `mastery_level` by 1 at streaks `2`, `4`, `6` (capped at `4`), and exits the Mistake Bank at `correct_streak >= 3`.
- **XP & Combo:** Normal correct = `10 XP`, Mistake Bank correct = `15 XP`, plus `+2 XP` per prior consecutive correct answer in the last 5 minutes (server-validated, capped at `+10 XP`). Wrong / "I don't know" = `2 XP` effort credit.
- **Level Curve:** Reaching level `n` requires `round(100 * n^1.5)` cumulative XP (Level 1 = `100`, Level 2 = `283`, Level 3 = `520`, etc.).

## Idempotency & Slug Generation
- Slugs are auto-generated as `slugify(f"{headword}-{item_type}")` (lowercase, hyphenated).
- Re-importing the same file updates changed records and leaves identical records untouched (`created / updated / unchanged / rejected`).
- Pass `--dry-run` to validate and preview counts without modifying PostgreSQL.
- Pass `--strict` to abort the entire import transaction if any row is rejected.
