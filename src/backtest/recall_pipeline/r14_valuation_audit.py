"""Label-free coverage audit for the R-14 valuation inputs.

This module deliberately stops at source coverage. It does not read evaluation
labels and does not generate candidates. Provider revision timing remains a
separate admission gate recorded in the output manifest.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable


VALUE_FIELDS = (
    "non_limited_a_market_cap_cny",
    "total_market_cap_cny",
    "pe_ttm",
    "pb_mrq",
)


def _partitions(root: Path, start: date, end: date) -> list[Path]:
    paths = []
    for path in sorted(root.glob("*.jsonl.gz")):
        try:
            partition = datetime.strptime(path.name[:8], "%Y%m%d").date()
        except ValueError:
            continue
        if start <= partition <= end:
            paths.append(path)
    return paths


def _records(path: Path) -> Iterable[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            value = json.loads(line)
            data = value.get("data", value)
            if isinstance(data, dict):
                yield data


def audit_valuation_inputs(
    reference_root: str | Path,
    start: date,
    end: date,
    output_root: str | Path,
) -> dict[str, Any]:
    """Write a reproducible, label-free R-14-A/B source coverage audit."""
    root = Path(reference_root).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"historical_reference directory not found: {root}")
    paths = _partitions(root, start, end)
    if not paths:
        raise ValueError("No historical_reference partitions overlap the requested interval")

    daily: list[dict[str, Any]] = []
    total_rows = 0
    duplicate_keys: set[tuple[str, str]] = set()
    seen: set[tuple[str, str]] = set()
    observed_at = Counter()
    coverage = Counter()
    positive = Counter()
    for path in paths:
        rows = 0
        day = path.stem[:8]
        for record in _records(path):
            symbol = str(record.get("secu_code") or record.get("code") or "")
            key = (day, symbol)
            if key in seen:
                duplicate_keys.add(key)
            seen.add(key)
            rows += 1
            total_rows += 1
            if record.get("observed_at"):
                observed_at[str(record["observed_at"])[:10]] += 1
            for field in VALUE_FIELDS:
                value = record.get(field)
                try:
                    valid = value is not None and float(value) == float(value)
                except (TypeError, ValueError):
                    valid = False
                if valid:
                    coverage[field] += 1
                    if float(value) > 0:
                        positive[field] += 1
        daily.append({"trade_date": day, "rows": rows})

    manifest = {
        "schema_version": 1,
        "strategy": "R-14-A/B",
        "audit_type": "label_free_valuation_source_coverage",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "partition_count": len(paths),
        "row_count": total_rows,
        "duplicate_security_days": len(duplicate_keys),
        "fields": {
            field: {
                "non_null": coverage[field],
                "positive": positive[field],
                "coverage": coverage[field] / total_rows,
            }
            for field in VALUE_FIELDS
        },
        "observed_at_dates": dict(observed_at),
        "provider_revision_history_verified": False,
        "labels_read": False,
        "candidates_generated": False,
        "status": "hold_pit_audit_pending",
        "source_root": str(root),
        "source_files": [
            {"name": path.name, "size": path.stat().st_size, "sha256": _sha256(path)}
            for path in paths
        ],
        "daily": daily,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit R-14 valuation source coverage without labels"
    )
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit_valuation_inputs(args.reference_root, args.start, args.end, args.output)
    print(
        json.dumps(
            {k: result[k] for k in ("partition_count", "row_count", "fields", "status")},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
