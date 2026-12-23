"""Label-free R-12 news archive adapter.

The archive development mode uses ``published_at`` as the event-time boundary.
It deliberately refuses unmapped events instead of guessing a security from free text.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


def _open_jsonl(path: Path):
    return (
        gzip.open(path, "rt", encoding="utf-8")
        if path.suffix == ".gz"
        else path.open("r", encoding="utf-8")
    )


def _parse_published(value: Any) -> datetime | None:
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        try:
            parsed = datetime.strptime(text[:10], "%Y-%m-%d")
        except ValueError:
            return None
    return parsed.replace(tzinfo=None) if parsed.tzinfo else parsed


def _content_fingerprint(record: dict[str, Any]) -> str:
    raw = record.get("raw") if isinstance(record.get("raw"), dict) else {}
    payload = {
        "source": record.get("source"),
        "event_id": record.get("event_id"),
        "story_key": record.get("story_key"),
        "published_at": record.get("published_at"),
        "title": record.get("title") or raw.get("title"),
        "content": record.get("content") or raw.get("content"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def iter_news(root: str | Path, start: str, end: str) -> Iterable[dict[str, Any]]:
    base = Path(root)
    start_day = datetime.strptime(start, "%Y-%m-%d").date()
    end_day = datetime.strptime(end, "%Y-%m-%d").date()
    for day_dir in sorted(base.iterdir()):
        if not day_dir.is_dir() or not day_dir.name.isdigit():
            continue
        for path in sorted(day_dir.glob("news_*.jsonl*")):
            with _open_jsonl(path) as stream:
                for line_number, line in enumerate(stream, 1):
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        yield {
                            "rejection_reason": "invalid_json",
                            "source_file": str(path),
                            "line": line_number,
                        }
                        continue
                    published = _parse_published(record.get("published_at"))
                    if published is None or not (start_day <= published.date() <= end_day):
                        continue
                    yield {**record, "source_file": str(path), "line": line_number}


def _load_name_map(reference_root: Path, day: str) -> dict[str, set[str]]:
    path = reference_root / f"{day.replace('-', '')}.jsonl.gz"
    if not path.is_file():
        return {}
    result: dict[str, set[str]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line).get("data", {})
            name = str(row.get("name") or "").strip()
            symbol = str(row.get("secu_code") or "").strip()
            if len(name) >= 3 and symbol:
                result.setdefault(name, set()).add(symbol)
    return result


def _link_symbols(
    record: dict[str, Any],
    reference_root: Path | None,
    name_cache: dict[str, dict[str, set[str]]] | None = None,
) -> tuple[list[str], str]:
    direct = record.get("related_symbols")
    if isinstance(direct, list) and direct:
        return sorted({str(symbol) for symbol in direct if symbol}), "provider_related_symbols"
    if reference_root is None:
        return [], "missing_security_mapping"
    text = f"{record.get('title') or ''} {record.get('content') or ''}"
    day = str(record.get("published_at", ""))[:10]
    if name_cache is not None and day not in name_cache:
        name_cache[day] = _load_name_map(reference_root, day)
    name_map = (
        name_cache.get(day, {}) if name_cache is not None else _load_name_map(reference_root, day)
    )
    hits: set[str] = set()
    matched_names = []
    for name, symbols in name_map.items():
        if name in text:
            matched_names.append(name)
            if len(symbols) == 1:
                hits.update(symbols)
    if hits and len(hits) <= 5:
        return sorted(hits), "historical_reference_exact_name"
    if matched_names:
        return [], "ambiguous_security_name"
    return [], "missing_security_mapping"


def audit_news(
    root: str | Path,
    start: str = "2021-01-01",
    end: str = "2025-12-31",
    reference_root: str | Path | None = None,
) -> dict[str, Any]:
    rows = list(iter_news(root, start, end))
    reference = Path(reference_root).expanduser() if reference_root else None
    name_cache: dict[str, dict[str, set[str]]] = {}
    seen: set[str] = set()
    unique = []
    duplicate_count = 0
    for record in rows:
        # story_key is the archive-level duplicate identity. Fall back to event_id
        # only when the provider did not supply a story key.
        identity = record.get("story_key") or record.get("event_id") or _content_fingerprint(record)
        key = f"{record.get('source', '')}:{identity}"
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        mapped, mapping_source = _link_symbols(record, reference, name_cache)
        reason = "" if mapped else mapping_source
        published = _parse_published(record.get("published_at"))
        unique.append(
            {
                "event_id": record.get("event_id"),
                "story_key": record.get("story_key"),
                "published_at": record.get("published_at"),
                "first_seen_at": record.get("first_seen_at"),
                "symbols": ";".join(mapped),
                "available_at_mode": "published_at_proxy",
                "rejection_reason": reason,
                "source_file": record.get("source_file"),
                "content_fingerprint": _content_fingerprint(record),
                "published_parse_ok": published is not None,
                "mapping_source": mapping_source,
            }
        )
    mapped_count = sum(bool(row["symbols"]) for row in unique)
    return {
        "schema_version": 1,
        "mode": "archive_development",
        "start_date": start,
        "end_date": end,
        "raw_records": len(rows),
        "unique_events": len(unique),
        "duplicate_records": duplicate_count,
        "mapped_events": mapped_count,
        "unmapped_events": len(unique) - mapped_count,
        "mapping_coverage": mapped_count / len(unique) if unique else 0.0,
        "first_seen_is_production_only": True,
        "reference_root": str(reference) if reference else None,
        "rows": unique,
    }


def write_audit(result: dict[str, Any], output_dir: str | Path) -> None:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    payload = {key: value for key, value in result.items() if key != "rows"}
    (target / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    rows = result["rows"]
    fields = list(rows[0]) if rows else ["event_id", "rejection_reason"]
    with (target / "events.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the R-12 news archive without labels")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--historical-reference", type=Path)
    args = parser.parse_args()
    write_audit(
        audit_news(args.input, args.start, args.end, args.historical_reference), args.output
    )


if __name__ == "__main__":
    main()
