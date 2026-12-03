"""Idempotent, transactional content-fix runner with before/after diffing and POS warnings."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from django.conf import settings
from django.db import transaction

from vocab.models import VocabItem
from vocab.utils import check_term_list_warnings

ALLOWED_SCALAR_FIELDS = frozenset(
    {
        "part_of_speech",
        "meaning",
        "simple_explanation",
        "hindi_gloss",
        "example_sentence",
        "mnemonic",
        "usage_note",
        "emoji",
        "difficulty",
        "frequency_score",
        "is_active",
    }
)
ALLOWED_LIST_FIELDS = frozenset({"synonyms", "antonyms", "example_sentences"})


@dataclass
class FixEntryDiff:
    item_id: int
    headword: str
    item_type: str
    reason: str
    changed: bool
    changed_fields: list[str]
    before: dict[str, Any]
    after: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


@dataclass
class FixReport:
    source_path: str
    dry_run: bool
    total_fixes: int = 0
    updated: int = 0
    unchanged: int = 0
    diffs: list[FixEntryDiff] = field(default_factory=list)
    warnings_count: int = 0
    log_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source_path": self.source_path,
            "dry_run": self.dry_run,
            "total_fixes": self.total_fixes,
            "updated": self.updated,
            "unchanged": self.unchanged,
            "warnings_count": self.warnings_count,
            "diffs": [
                {
                    "item_id": d.item_id,
                    "headword": d.headword,
                    "item_type": d.item_type,
                    "reason": d.reason,
                    "changed": d.changed,
                    "changed_fields": d.changed_fields,
                    "before": d.before,
                    "after": d.after,
                    "warnings": d.warnings,
                }
                for d in self.diffs
            ],
        }


def _dedupe_clean_list(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in values:
        cleaned = str(raw).strip()
        if not cleaned:
            continue
        low = cleaned.lower()
        if low in seen:
            continue
        seen.add(low)
        out.append(cleaned)
    return out


def _snapshot_item(item: VocabItem) -> dict[str, Any]:
    return {
        "part_of_speech": item.part_of_speech,
        "synonyms": list(item.synonyms or []),
        "antonyms": list(item.antonyms or []),
        "example_sentence": item.example_sentence,
        "example_sentences": list(item.example_sentences or []),
        "meaning": item.meaning,
        "simple_explanation": item.simple_explanation,
        "usage_note": item.usage_note,
        "difficulty": item.difficulty,
    }


def _apply_changes_to_item(item: VocabItem, changes: dict[str, Any]) -> list[str]:
    if not isinstance(changes, dict):
        raise ValueError("'changes' must be a JSON object.")

    unknown_ops = set(changes.keys()) - {
        "set",
        "remove_from_list",
        "add_to_list",
        "replace_in_list",
    }
    if unknown_ops:
        raise ValueError(f"Unsupported fix operation(s): {sorted(unknown_ops)}")

    touched: set[str] = set()

    # 1. Explicit scalar/list replacements
    for field_name, val in (changes.get("set") or {}).items():
        if field_name in ALLOWED_LIST_FIELDS:
            if not isinstance(val, list):
                raise ValueError(f"Field '{field_name}' requires a list value.")
            cleaned_list = (
                [str(s).strip() for s in val if str(s).strip()][:4]
                if field_name == "example_sentences"
                else _dedupe_clean_list(val)
            )
            if getattr(item, field_name) != cleaned_list:
                setattr(item, field_name, cleaned_list)
                touched.add(field_name)
            if field_name == "example_sentences" and cleaned_list:
                if item.example_sentence != cleaned_list[0]:
                    item.example_sentence = cleaned_list[0]
                    touched.add("example_sentence")
        elif field_name in ALLOWED_SCALAR_FIELDS:
            new_val = val.strip() if isinstance(val, str) else val
            if getattr(item, field_name) != new_val:
                setattr(item, field_name, new_val)
                touched.add(field_name)
        else:
            raise ValueError(f"Field '{field_name}' is not allowed in content fixes.")

    # 2. Remove from list (case-insensitive)
    for field_name, to_remove in (changes.get("remove_from_list") or {}).items():
        if field_name not in ALLOWED_LIST_FIELDS:
            raise ValueError(f"remove_from_list only supports {sorted(ALLOWED_LIST_FIELDS)}.")
        remove_low = {str(x).strip().lower() for x in to_remove if str(x).strip()}
        current = list(getattr(item, field_name) or [])
        filtered = [x for x in current if str(x).strip().lower() not in remove_low]
        if filtered != current:
            setattr(item, field_name, filtered)
            touched.add(field_name)

    # 3. Replace in list in-place (preserving position, deduplicating case-insensitively)
    for field_name, replacements in (changes.get("replace_in_list") or {}).items():
        if field_name not in ALLOWED_LIST_FIELDS:
            raise ValueError(f"replace_in_list only supports {sorted(ALLOWED_LIST_FIELDS)}.")
        rep_map = {
            str(k).strip().lower(): (v if isinstance(v, list) else [v])
            for k, v in replacements.items()
        }
        current = list(getattr(item, field_name) or [])
        expanded: list[str] = []
        for entry in current:
            key = str(entry).strip().lower()
            if key in rep_map:
                expanded.extend(str(r).strip() for r in rep_map[key] if str(r).strip())
            else:
                expanded.append(str(entry).strip())
        deduped = _dedupe_clean_list(expanded)
        if deduped != current:
            setattr(item, field_name, deduped)
            touched.add(field_name)

    # 4. Add to list (idempotent append)
    for field_name, to_add in (changes.get("add_to_list") or {}).items():
        if field_name not in ALLOWED_LIST_FIELDS:
            raise ValueError(f"add_to_list only supports {sorted(ALLOWED_LIST_FIELDS)}.")
        current = list(getattr(item, field_name) or [])
        seen_low = {str(x).strip().lower() for x in current}
        updated = list(current)
        for cand in to_add:
            cleaned = str(cand).strip()
            if cleaned and cleaned.lower() not in seen_low:
                updated.append(cleaned)
                seen_low.add(cleaned.lower())
        if field_name == "example_sentences":
            updated = updated[:4]
        if updated != current:
            setattr(item, field_name, updated)
            touched.add(field_name)

    return sorted(touched)


def default_fix_log_path() -> Path:
    return Path(settings.BASE_DIR).parent / "docs" / "audit_data" / "phase0_fix_log.json"


def apply_content_fixes_file(
    path: Path,
    *,
    dry_run: bool = False,
    log_path: Path | None = None,
) -> FixReport:
    """Validate and apply all fixes from `path` in a single atomic transaction."""
    if not path.exists():
        raise FileNotFoundError(f"Fix manifest not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("fixes"), list):
        fixes = payload["fixes"]
    elif isinstance(payload, list):
        fixes = payload
    else:
        raise ValueError("Fix manifest must be a list or an object with a 'fixes' list.")

    report = FixReport(source_path=str(path), dry_run=dry_run, total_fixes=len(fixes))

    with transaction.atomic():
        for idx, entry in enumerate(fixes, start=1):
            if not isinstance(entry, dict):
                raise ValueError(f"Fix #{idx} must be a JSON object.")
            headword = str(entry.get("headword", "")).strip()
            item_type = str(entry.get("item_type", "")).strip().lower()
            reason = str(entry.get("reason", "")).strip()
            changes = entry.get("changes")
            if not headword or not item_type or not reason or changes is None:
                raise ValueError(
                    f"Fix #{idx} requires 'headword', 'item_type', 'reason', and 'changes'."
                )

            matches = list(
                VocabItem.objects.select_for_update().filter(
                    headword__iexact=headword, item_type=item_type
                )
            )
            if not matches:
                raise ValueError(
                    f"Fix #{idx}: VocabItem ({headword!r}, {item_type!r}) not found."
                )
            if len(matches) > 1:
                raise ValueError(
                    f"Fix #{idx}: Multiple VocabItem rows match ({headword!r}, {item_type!r})."
                )
            item = matches[0]
            before = _snapshot_item(item)

            changed_fields = _apply_changes_to_item(item, changes)
            item.full_clean()

            if changed_fields:
                item.save()
                report.updated += 1
            else:
                report.unchanged += 1

            warnings = check_term_list_warnings(
                headword=item.headword,
                item_type=item.item_type,
                part_of_speech=item.part_of_speech,
                synonyms=item.synonyms,
                antonyms=item.antonyms,
            )
            report.warnings_count += len(warnings)
            after = _snapshot_item(item)

            report.diffs.append(
                FixEntryDiff(
                    item_id=item.id,
                    headword=item.headword,
                    item_type=item.item_type,
                    reason=reason,
                    changed=bool(changed_fields),
                    changed_fields=changed_fields,
                    before=before,
                    after=after,
                    warnings=warnings,
                )
            )

        if dry_run:
            transaction.set_rollback(True)

    if not dry_run:
        target_log = log_path or default_fix_log_path()
        target_log.parent.mkdir(parents=True, exist_ok=True)
        target_log.write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        report.log_path = str(target_log)

    return report
