from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from django.db import transaction
from django.utils.text import slugify

from vocab.models import ItemPyqTag, VocabItem
from vocab.utils import build_search_text, check_term_list_warnings

MIN_MEANING_LENGTH = 5
VALID_ITEM_TYPES = set(VocabItem.ItemType.values)


@dataclass
class RowError:
    row: int
    reason: str
    headword: str = ""


@dataclass
class ImportReport:
    created: int = 0
    updated: int = 0
    unchanged: int = 0
    rejected: int = 0
    errors: list[RowError] = field(default_factory=list)
    warnings: list[RowError] = field(default_factory=list)
    dry_run: bool = False
    aborted: bool = False


def make_vocab_slug(headword: str, item_type: str) -> str:
    """Build deterministic lowercase hyphenated slug from headword and item_type."""
    base = slugify(f"{headword}-{item_type}")
    return base[:255]


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def sentence_contains_headword(sentence: str, headword: str) -> bool:
    """Check whether `sentence` contains `headword` (case-insensitive, simple inflections)."""
    s_low = sentence.strip().lower()
    hw = headword.strip().lower()
    if not s_low or not hw:
        return False

    if " " in hw or "-" in hw:
        if hw in s_low:
            return True
        tokens = re.findall(r"[a-z0-9]+", hw)
        return bool(tokens) and all(re.search(rf"\b{re.escape(t)}(?:s|es|ed|ing)?\b", s_low) for t in tokens)

    patterns = [rf"\b{re.escape(hw)}(?:s|es|ed|d|ing|er|est|ly|ness)?\b"]
    if hw.endswith("e") and len(hw) > 2:
        patterns.append(rf"\b{re.escape(hw[:-1])}(?:ing|ed|es|er|est)\b")
    if hw.endswith("y") and len(hw) > 2:
        patterns.append(rf"\b{re.escape(hw[:-1])}(?:ies|ied|ier|iest|ily)\b")
    if len(hw) >= 3 and hw[-1] not in "aeiouwxy":
        patterns.append(rf"\b{re.escape(hw)}{re.escape(hw[-1])}(?:ed|ing|er|est)\b")

    return any(re.search(p, s_low) for p in patterns)


def _parse_sentences_list(raw: Any, *, is_csv: bool) -> list[str]:
    if raw is None or raw == "":
        return []
    if is_csv:
        if not isinstance(raw, str):
            raise ValueError("example_sentences must be a string in CSV.")
        entries = [part.strip() for part in raw.split("|") if part.strip()]
    else:
        if not isinstance(raw, list):
            raise ValueError("example_sentences must be a list.")
        entries = []
        for entry in raw:
            if not isinstance(entry, str):
                raise ValueError("example_sentences must contain strings only.")
            cleaned = entry.strip()
            if not cleaned:
                raise ValueError("example_sentences cannot contain empty strings.")
            entries.append(cleaned)
    if len(entries) > 4:
        raise ValueError("example_sentences can contain at most 4 entries.")
    return entries


def _parse_term_list(raw: Any, field_name: str, *, is_csv: bool) -> list[str]:
    if raw is None or raw == "":
        return []
    if is_csv:
        if not isinstance(raw, str):
            raise ValueError(f"{field_name} must be a string in CSV.")
        items = [part.strip() for part in raw.split("|")]
    else:
        if not isinstance(raw, list):
            raise ValueError(f"{field_name} must be a list.")
        items = []
        for entry in raw:
            if not isinstance(entry, str):
                raise ValueError(f"{field_name} must contain strings only.")
            items.append(entry.strip())

    for entry in items:
        if entry == "":
            raise ValueError(f"{field_name} contains an empty string.")

    seen_lower: set[str] = set()
    for entry in items:
        low = entry.lower()
        if low in seen_lower:
            raise ValueError(f"{field_name} contains duplicate entry '{entry}'.")
        seen_lower.add(low)

    return items


def _parse_pyq_tags(raw: Any, *, is_csv: bool) -> list[dict[str, Any]]:
    if raw is None or raw == "":
        return []
    if is_csv:
        if isinstance(raw, str):
            raw = raw.strip()
            if not raw:
                return []
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"pyq_tags CSV cell must be valid JSON array: {exc}") from exc
    if not isinstance(raw, list):
        raise ValueError("pyq_tags must be a list.")

    parsed: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str, str]] = set()
    for idx, tag in enumerate(raw, start=1):
        if not isinstance(tag, dict):
            raise ValueError(f"pyq_tags[{idx}] must be an object.")
        exam = _clean_text(tag.get("exam") or "SSC CGL")
        tier = _clean_text(tag.get("tier"))
        shift = _clean_text(tag.get("shift"))
        asked_as = _clean_text(tag.get("asked_as"))
        try:
            year = int(tag.get("year"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"pyq_tags[{idx}].year must be an integer.") from exc
        if not exam or not tier:
            raise ValueError(f"pyq_tags[{idx}] requires non-empty exam and tier.")
        if not (2000 <= year <= 2100):
            raise ValueError(f"pyq_tags[{idx}].year must be between 2000 and 2100.")
        key = (exam, year, tier, shift)
        if key in seen_keys:
            raise ValueError(f"pyq_tags contains duplicate tag {key}.")
        seen_keys.add(key)
        parsed.append(
            {
                "exam": exam,
                "year": year,
                "tier": tier,
                "shift": shift,
                "asked_as": asked_as,
            }
        )
    return parsed


def _validate_record(
    raw: dict[str, Any], *, is_csv: bool
) -> tuple[dict[str, Any], list[str]]:
    if not isinstance(raw, dict):
        raise ValueError("Record must be an object.")

    item_type = _clean_text(raw.get("item_type")).lower()
    if not item_type:
        raise ValueError("Missing required field 'item_type'.")
    if item_type not in VALID_ITEM_TYPES:
        raise ValueError(
            f"Invalid item_type '{item_type}'. Allowed: {sorted(VALID_ITEM_TYPES)}."
        )

    headword = _clean_text(raw.get("headword"))
    if not headword:
        raise ValueError("Missing required field 'headword'.")

    meaning = _clean_text(raw.get("meaning"))
    if not meaning:
        raise ValueError("Missing required field 'meaning'.")
    if len(meaning) < MIN_MEANING_LENGTH:
        raise ValueError(f"meaning must be at least {MIN_MEANING_LENGTH} characters.")

    example_sentence = _clean_text(raw.get("example_sentence"))
    example_sentences = _parse_sentences_list(raw.get("example_sentences"), is_csv=is_csv)
    if example_sentences:
        example_sentence = example_sentences[0]
    elif example_sentence:
        example_sentences = [example_sentence]

    warnings: list[str] = []
    for sent in example_sentences:
        if not sentence_contains_headword(sent, headword):
            if item_type == VocabItem.ItemType.IDIOM:
                warnings.append(
                    f"Idiom example sentence does not literally match '{headword}': {sent!r}"
                )
            else:
                raise ValueError(
                    f"Example sentence must contain headword '{headword}': {sent!r}"
                )

    raw_diff = raw.get("difficulty")
    if raw_diff is None or raw_diff == "":
        raise ValueError("Missing required field 'difficulty'.")
    try:
        difficulty = int(raw_diff)
    except (TypeError, ValueError) as exc:
        raise ValueError("difficulty must be an integer between 1 and 5.") from exc
    if not (1 <= difficulty <= 5):
        raise ValueError(f"difficulty must be between 1 and 5 (got {difficulty}).")

    simple_explanation = _clean_text(raw.get("simple_explanation"))
    hindi_gloss = _clean_text(raw.get("hindi_gloss"))
    mnemonic = _clean_text(raw.get("mnemonic"))
    usage_note = _clean_text(raw.get("usage_note"))
    emoji = _clean_text(raw.get("emoji"))
    if len(emoji) > 4:
        raise ValueError(f"emoji must be at most 4 characters (got {len(emoji)}).")
    phonetic = _clean_text(raw.get("phonetic"))[:120]
    part_of_speech = _clean_text(raw.get("part_of_speech"))[:40]

    raw_freq = raw.get("frequency_score")
    if raw_freq is None or raw_freq == "":
        frequency_score = 50
    else:
        try:
            frequency_score = max(0, int(raw_freq))
        except (TypeError, ValueError) as exc:
            raise ValueError("frequency_score must be a non-negative integer.") from exc

    synonyms = _parse_term_list(raw.get("synonyms"), "synonyms", is_csv=is_csv)
    antonyms = _parse_term_list(raw.get("antonyms"), "antonyms", is_csv=is_csv)

    headword_lower = headword.lower()
    syn_lower = {s.lower() for s in synonyms}
    ant_lower = {a.lower() for a in antonyms}

    if headword_lower in syn_lower:
        raise ValueError(f"headword '{headword}' cannot appear in its own synonyms.")
    if headword_lower in ant_lower:
        raise ValueError(f"headword '{headword}' cannot appear in its own antonyms.")

    overlap = syn_lower & ant_lower
    if overlap:
        raise ValueError(f"synonyms and antonyms overlap on: {sorted(overlap)}.")

    slug = make_vocab_slug(headword, item_type)
    if not slug:
        raise ValueError("Could not generate a valid slug from headword and item_type.")

    pyq_tags = _parse_pyq_tags(raw.get("pyq_tags"), is_csv=is_csv)
    warnings.extend(
        check_term_list_warnings(
            headword=headword,
            item_type=item_type,
            part_of_speech=part_of_speech,
            synonyms=synonyms,
            antonyms=antonyms,
        )
    )
    search_text = build_search_text(
        headword=headword,
        meaning=meaning,
        hindi_gloss=hindi_gloss,
        synonyms=synonyms,
        antonyms=antonyms,
    )

    return (
        {
            "slug": slug,
            "item_type": item_type,
            "headword": headword,
            "phonetic": phonetic,
            "part_of_speech": part_of_speech,
            "meaning": meaning,
            "simple_explanation": simple_explanation,
            "hindi_gloss": hindi_gloss,
            "synonyms": synonyms,
            "antonyms": antonyms,
            "example_sentence": example_sentence,
            "example_sentences": example_sentences,
            "mnemonic": mnemonic,
            "usage_note": usage_note,
            "emoji": emoji,
            "difficulty": difficulty,
            "frequency_score": frequency_score,
            "search_text": search_text,
            "pyq_tags": pyq_tags,
        },
        warnings,
    )


def load_raw_records(path: Path, fmt: str | None = None) -> tuple[list[dict[str, Any]], bool]:
    """Load JSON or CSV records from disk, returning (records, is_csv)."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    resolved_fmt = (fmt or path.suffix.lstrip(".")).lower()
    if resolved_fmt == "json":
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if isinstance(payload, dict) and isinstance(payload.get("items"), list):
            return payload["items"], False
        if isinstance(payload, list):
            return payload, False
        raise ValueError("JSON file must contain a list of records or an object with an 'items' list.")

    if resolved_fmt == "csv":
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            return list(reader), True

    raise ValueError(f"Unsupported format '{resolved_fmt}'. Expected 'json' or 'csv'.")


def _sync_pyq_tags(item: VocabItem, incoming_tags: list[dict[str, Any]]) -> bool:
    """Sync ItemPyqTag rows for an item; returns True if tags changed."""
    existing_tags = list(item.pyq_tags.all())
    existing_map = {
        (t.exam, t.year, t.tier, t.shift): t
        for t in existing_tags
    }
    incoming_map = {
        (t["exam"], t["year"], t["tier"], t["shift"]): t
        for t in incoming_tags
    }

    changed = False
    to_delete_ids = [
        t.id for key, t in existing_map.items() if key not in incoming_map
    ]
    if to_delete_ids:
        ItemPyqTag.objects.filter(id__in=to_delete_ids).delete()
        changed = True

    for key, tag_data in incoming_map.items():
        if key not in existing_map:
            ItemPyqTag.objects.create(item=item, **tag_data)
            changed = True
        else:
            existing_obj = existing_map[key]
            if existing_obj.asked_as != tag_data["asked_as"]:
                existing_obj.asked_as = tag_data["asked_as"]
                existing_obj.save(update_fields=["asked_as"])
                changed = True

    return changed


def import_vocab_file(
    path: Path,
    *,
    fmt: str | None = None,
    dry_run: bool = False,
    strict: bool = False,
) -> ImportReport:
    """Validate and idempotently upsert VocabItem records in a single transaction."""
    records, is_csv = load_raw_records(path, fmt=fmt)
    report = ImportReport(dry_run=dry_run)

    validated_rows: list[tuple[int, dict[str, Any]]] = []
    seen_slugs: set[str] = set()

    for idx, raw in enumerate(records, start=1):
        headword_hint = _clean_text(raw.get("headword")) if isinstance(raw, dict) else ""
        try:
            cleaned, row_warnings = _validate_record(raw, is_csv=is_csv)
            if cleaned["slug"] in seen_slugs:
                raise ValueError(f"Duplicate slug '{cleaned['slug']}' within input file.")
            seen_slugs.add(cleaned["slug"])
            for w in row_warnings:
                report.warnings.append(RowError(row=idx, reason=w, headword=headword_hint))
            validated_rows.append((idx, cleaned))
        except ValueError as exc:
            report.rejected += 1
            report.errors.append(RowError(row=idx, reason=str(exc), headword=headword_hint))

    if strict and report.rejected > 0:
        report.aborted = True
        return report

    with transaction.atomic():
        for _row_num, row in validated_rows:
            tags = row.pop("pyq_tags")
            slug = row["slug"]

            existing = VocabItem.objects.prefetch_related("pyq_tags").filter(slug=slug).first()
            if existing is None:
                item = VocabItem.objects.create(**row)
                for tag_data in tags:
                    ItemPyqTag.objects.create(item=item, **tag_data)
                report.created += 1
            else:
                fields_changed = False
                for field_name, new_val in row.items():
                    if getattr(existing, field_name) != new_val:
                        setattr(existing, field_name, new_val)
                        fields_changed = True
                if fields_changed:
                    existing.save()
                tags_changed = _sync_pyq_tags(existing, tags)
                if fields_changed or tags_changed:
                    report.updated += 1
                else:
                    report.unchanged += 1

        if dry_run:
            transaction.set_rollback(True)

    return report
