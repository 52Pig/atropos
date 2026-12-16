"""Build shared, point-in-time-safe daily targets for recall and ranking evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import re
import shutil
import time
import uuid
from collections import deque
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

try:
    import orjson
except ImportError:
    orjson = None


logger = logging.getLogger(__name__)
LABEL_FIELDS = [
    "signal_date",
    "symbol",
    "forward_end_date",
    "forward_return_5d",
    "recall_target",
    "rank_target",
    "label_status",
]
SUMMARY_FIELDS = [
    "signal_date",
    "forward_end_date",
    "observed_symbols",
    "st_symbols_excluded",
    "young_symbols_excluded",
    "zero_volume_symbols_excluded",
    "evaluation_universe_size",
    "valid_labels",
    "missing_future_close",
    "recall_target_count",
    "rank_target_count",
    "recall_target_rate",
    "not_matured_symbols",
]


def _read_partition(
    path: Path, expected_day: date
) -> tuple[dict[str, tuple[float, bool, bool]], str]:
    """Read adjusted closes and signal-day ST state from one PIT daily partition."""
    digest = hashlib.sha256()
    records_by_symbol = {}
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            records = orjson.loads(line) if orjson else json.loads(line)
            if not isinstance(records, dict):
                raise ValueError(f"Expected a symbol mapping in PIT partition {path}")
            for symbol, record in records.items():
                if not re.fullmatch(r"\d{6}", symbol):
                    continue
                info = record.get("i", {})
                if info.get("trade_date") != expected_day.strftime("%Y%m%d"):
                    raise ValueError(f"PIT date disagrees with partition name for {symbol}: {path}")
                if info.get("front_adjusted") is not False:
                    raise ValueError(f"PIT prices are not certified as non-front-adjusted: {path}")
                if info.get("adjustment_basis_uses_future_actions") is not False:
                    raise ValueError(
                        f"PIT adjustment basis does not certify no future actions: {path}"
                    )
                post_close = info.get("post_close", {})
                close = post_close.get("bar_close")
                if close is None:
                    minutes = record.get("d", [])
                    close = minutes[-1][2] if minutes else None
                if close is None:
                    continue
                close = float(close)
                if not math.isfinite(close) or close <= 0:
                    continue
                volume = post_close.get("daily_volume")
                has_trading_volume = volume is None or float(volume) > 0
                name = str(info.get("name") or "").upper()
                records_by_symbol[symbol] = (close, "ST" in name, has_trading_volume)
    return records_by_symbol, digest.hexdigest()


def _partition_date(path: Path) -> date:
    match = re.search(r"(\d{8})$", path.stem)
    if not match:
        raise ValueError(f"Cannot read trade date from PIT partition name: {path.name}")
    return datetime.strptime(match.group(1), "%Y%m%d").date()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _partition_paths(input_root: Path, start: date, end: date) -> list[Path]:
    paths = sorted(
        path
        for year_dir in input_root.iterdir()
        if year_dir.is_dir() and year_dir.name.isdigit() and int(year_dir.name) >= start.year
        for path in year_dir.glob("hs_quant_base_*.json")
    )
    dated_paths = [(path, _partition_date(path)) for path in paths]
    source_paths = [path for path, day in dated_paths if day >= start]
    session_dates = [day for _, day in dated_paths if day >= start]
    if not source_paths:
        raise FileNotFoundError("No PIT trading partitions overlap the requested start date")
    if len(session_dates) != len(set(session_dates)) or session_dates != sorted(session_dates):
        raise ValueError("PIT partitions must have unique, sorted trading dates")
    end_index = next((i for i, day in enumerate(session_dates) if day > end), None)
    if end_index is None:
        return source_paths
    return source_paths[: min(end_index + 5, len(source_paths))]


def build_evaluation_dataset(
    input_root: Path,
    output_root: Path,
    start: date,
    end: date,
    *,
    minimum_listing_sessions: int = 20,
    rank_target_count: int = 20,
    timeout_seconds: float = 86_400,
) -> dict:
    """Stream PIT partitions into monthly CSV shards and a daily audit summary."""
    input_root = Path(input_root).resolve()
    output_root = Path(output_root).resolve()
    if end < start or minimum_listing_sessions < 0 or rank_target_count <= 0:
        raise ValueError("Invalid date range, minimum listing age, or rank target count")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if not input_root.is_dir():
        raise FileNotFoundError(f"PIT input directory does not exist: {input_root}")
    if output_root.exists():
        raise FileExistsError(f"Evaluation dataset output already exists: {output_root}")

    partitions = _partition_paths(input_root, start, end)
    temporary_root = output_root.with_name(f"{output_root.name}.building-{uuid.uuid4().hex[:8]}")
    labels_root = temporary_root / "labels"
    labels_root.mkdir(parents=True)
    deadline = time.monotonic() + timeout_seconds
    window = deque(maxlen=6)
    first_seen_session = {}
    summary_rows = []
    source_records = []
    output_records = []
    input_end = _partition_date(partitions[-1])

    try:
        for index, path in enumerate(partitions):
            if time.monotonic() > deadline:
                raise TimeoutError("Evaluation dataset generation exceeded its configured deadline")
            day = _partition_date(path)
            records, source_hash = _read_partition(path, day)
            source_records.append(
                {"date": day.isoformat(), "path": str(path), "sha256": source_hash}
            )
            for symbol in records:
                first_seen_session.setdefault(symbol, index)
            window.append((day, records))

            if len(window) < 6:
                continue
            signal_day, signal_records = window[0]
            forward_day, forward_records = window[-1]
            if not start <= signal_day <= end:
                continue

            eligible = {}
            st_excluded = 0
            young_excluded = 0
            zero_volume_excluded = 0
            for symbol, (close, is_st, has_volume) in signal_records.items():
                if is_st:
                    st_excluded += 1
                    continue
                if not has_volume:
                    zero_volume_excluded += 1
                    continue
                first_session = first_seen_session[symbol]
                if first_session > 0 and index - 5 - first_session < minimum_listing_sessions:
                    young_excluded += 1
                    continue
                eligible[symbol] = close

            rows = []
            recall_targets = []
            missing_future = 0
            for symbol in sorted(eligible):
                future = forward_records.get(symbol)
                if future is None or eligible[symbol] <= 0:
                    rows.append(
                        {
                            "signal_date": signal_day.isoformat(),
                            "symbol": symbol,
                            "forward_end_date": forward_day.isoformat(),
                            "forward_return_5d": "",
                            "recall_target": "",
                            "rank_target": "",
                            "label_status": "missing_future_close",
                        }
                    )
                    missing_future += 1
                    continue
                start_price = Decimal(str(eligible[symbol]))
                end_price = Decimal(str(future[0]))
                forward_return = end_price / start_price - Decimal(1)
                is_recall_target = end_price > start_price * Decimal("1.03")
                row = {
                    "signal_date": signal_day.isoformat(),
                    "symbol": symbol,
                    "forward_end_date": forward_day.isoformat(),
                    "forward_return_5d": format(forward_return, ".17g"),
                    "recall_target": str(is_recall_target).lower(),
                    "rank_target": "false",
                    "label_status": "valid",
                }
                rows.append(row)
                if is_recall_target:
                    recall_targets.append((forward_return, symbol, row))

            for _, _, row in sorted(recall_targets, key=lambda value: (-value[0], value[1]))[
                :rank_target_count
            ]:
                row["rank_target"] = "true"

            shard = labels_root / f"{signal_day:%Y%m}.csv"
            is_new_shard = not shard.exists()
            with shard.open("a", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=LABEL_FIELDS)
                if is_new_shard:
                    writer.writeheader()
                writer.writerows(rows)
            output_records.append(shard)
            valid_labels = len(eligible) - missing_future
            summary_rows.append(
                {
                    "signal_date": signal_day.isoformat(),
                    "forward_end_date": forward_day.isoformat(),
                    "observed_symbols": len(signal_records),
                    "st_symbols_excluded": st_excluded,
                    "young_symbols_excluded": young_excluded,
                    "zero_volume_symbols_excluded": zero_volume_excluded,
                    "evaluation_universe_size": len(eligible),
                    "valid_labels": valid_labels,
                    "missing_future_close": missing_future,
                    "recall_target_count": len(recall_targets),
                    "rank_target_count": min(len(recall_targets), rank_target_count),
                    "recall_target_rate": (
                        format(len(recall_targets) / valid_labels, ".12g") if valid_labels else ""
                    ),
                    "not_matured_symbols": 0,
                }
            )
            if index % 100 == 0 or index == len(partitions) - 1:
                message = (
                    f"processed {index + 1}/{len(partitions)} partitions; "
                    f"labels through {signal_day}; universe={len(eligible)}"
                )
                logger.info(message)
                print(message, flush=True)

        first_window_index = len(partitions) - len(window)
        tail_start = max(0, len(window) - 5)
        for offset in range(tail_start, len(window)):
            signal_day, signal_records = window[offset]
            if not start <= signal_day <= end:
                continue
            signal_index = first_window_index + offset
            eligible = {}
            st_excluded = 0
            young_excluded = 0
            zero_volume_excluded = 0
            for symbol, (close, is_st, has_volume) in signal_records.items():
                if is_st:
                    st_excluded += 1
                    continue
                if not has_volume:
                    zero_volume_excluded += 1
                    continue
                first_session = first_seen_session[symbol]
                if first_session > 0 and signal_index - first_session < minimum_listing_sessions:
                    young_excluded += 1
                    continue
                eligible[symbol] = close

            rows = [
                {
                    "signal_date": signal_day.isoformat(),
                    "symbol": symbol,
                    "forward_end_date": "",
                    "forward_return_5d": "",
                    "recall_target": "",
                    "rank_target": "",
                    "label_status": "not_matured",
                }
                for symbol in sorted(eligible)
            ]
            shard = labels_root / f"{signal_day:%Y%m}.csv"
            is_new_shard = not shard.exists()
            with shard.open("a", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=LABEL_FIELDS)
                if is_new_shard:
                    writer.writeheader()
                writer.writerows(rows)
            output_records.append(shard)
            summary_rows.append(
                {
                    "signal_date": signal_day.isoformat(),
                    "forward_end_date": "",
                    "observed_symbols": len(signal_records),
                    "st_symbols_excluded": st_excluded,
                    "young_symbols_excluded": young_excluded,
                    "zero_volume_symbols_excluded": zero_volume_excluded,
                    "evaluation_universe_size": len(eligible),
                    "valid_labels": 0,
                    "missing_future_close": 0,
                    "recall_target_count": 0,
                    "rank_target_count": 0,
                    "recall_target_rate": "",
                    "not_matured_symbols": len(eligible),
                }
            )

        summary_path = temporary_root / "daily_summary.csv"
        with summary_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(summary_rows)

        unique_shards = sorted(set(output_records))
        output_hashes = {}
        for path in unique_shards + [summary_path]:
            relative = path.relative_to(temporary_root).as_posix()
            output_hashes[relative] = _sha256_file(path)

        manifest = {
            "schema_version": 1,
            "dataset": "recall_rank_targets",
            "dataset_version": "v1",
            "period": {"signal_start": start.isoformat(), "signal_end": end.isoformat()},
            "target_definition": {
                "price": "PIT post-close adjusted close, adjustment_basis_uses_future_actions=false",
                "horizon_trading_sessions": 5,
                "recall_target": "forward_return_5d > 0.03",
                "rank_target": (
                    f"top {rank_target_count} forward_return_5d values among "
                    "recall_target=true per signal date"
                ),
                "tie_break": "symbol ascending",
                "rank_target_count": rank_target_count,
            },
            "universe_definition": {
                "source": "symbols with a valid PIT close on signal date",
                "exclude_st": True,
                "exclude_zero_volume": True,
                "minimum_listing_sessions": minimum_listing_sessions,
                "delisted_symbols": "retained on dates where they have a signal-date bar",
            },
            "storage": {
                "format": "UTF-8 CSV",
                "partition": "one file per signal month under labels/",
                "label_fields": LABEL_FIELDS,
                "summary_file": "daily_summary.csv",
            },
            "input": {"root": str(input_root), "partitions": source_records},
            "input_end_date": input_end.isoformat(),
            "outputs": output_hashes,
            "signal_days": len(summary_rows),
            "not_matured_signal_days": sum(
                1 for row in summary_rows if int(row["not_matured_symbols"]) > 0
            ),
            "label_rows": sum(int(row["evaluation_universe_size"]) for row in summary_rows),
        }
        manifest_path = temporary_root / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        output_root.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary_root, output_root)
        return {
            "output": str(output_root),
            "signal_days": len(summary_rows),
            "manifest": str(output_root / "manifest.json"),
        }
    except BaseException:
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        choices=("v1", "v2"),
        default="v1",
        help="v1 legacy close labels, v2 next-session high stress labels",
    )
    parser.add_argument("--references", type=Path, help="v2 offline Tushare reference cache")
    parser.add_argument(
        "--input", type=Path, required=True, help="v1 PIT partitions or v2 prepared PIT market root"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="New dataset output directory. Existing output is never overwritten.",
    )
    parser.add_argument("--start", type=date.fromisoformat, default=date(2000, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025, 12, 31))
    parser.add_argument("--minimum-listing-sessions", type=int, default=20)
    parser.add_argument("--rank-target-count", type=int, default=20)
    parser.add_argument("--timeout-seconds", type=float, default=86_400)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    builder = build_evaluation_dataset
    options = {}
    if args.version == "v2":
        from .evaluation_v2 import build_v2

        if not args.references:
            parser.error("--version v2 requires --references")
        builder = build_v2
        options["reference_root"] = args.references
    elif args.references:
        parser.error("--references requires --version v2")
    args.output = (
        args.output or Path("output/evaluation_datasets/recall_rank_targets") / args.version
    )
    result = builder(
        input_root=args.input,
        output_root=args.output,
        start=args.start,
        end=args.end,
        **options,
        minimum_listing_sessions=args.minimum_listing_sessions,
        rank_target_count=args.rank_target_count,
        timeout_seconds=args.timeout_seconds,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
