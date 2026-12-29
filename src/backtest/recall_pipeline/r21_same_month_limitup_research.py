"""Freeze R-21 candidates and evaluate them with the shared v2 multi-route evaluator."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import shutil
import subprocess
import time
from bisect import bisect_right, bisect_left
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from .multi_route_metrics import compute as compute_multi_route

BASELINE = ("momentum_60_skip_1", "intraday_price_elasticity_ols", "r10_trend_band")
ROUTES = (*BASELINE, "r21_same_month_limit_up")


def load_events(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    events = defaultdict(lambda: defaultdict(dict))
    for event in payload["closed_limit_up_events"]:
        event_day = date.fromisoformat(event["date"])
        events[(event_day.year, event_day.month)][event["symbol"]][event["date"]] = True
    return events


def write_candidates(
    market_dir: Path,
    status_file: Path,
    reference_root: Path,
    event_file: Path,
    signal_days: set[str],
    route_dir: Path,
    timeout_seconds: int,
):
    events = load_events(event_file)
    by_day = defaultdict(list)
    daily_coverage = {}
    calendar_file = market_dir / "000001.csv"
    with calendar_file.open(encoding="utf-8-sig", newline="") as stream:
        calendar = sorted({date.fromisoformat(row["date"]) for row in csv.DictReader(stream)})
    session_index = {day: index for index, day in enumerate(calendar)}
    listing_dates = load_listing_dates(reference_root)
    listing_indices = {
        symbol: bisect_left(calendar, listed) for symbol, listed in listing_dates.items()
    }
    st_changes = load_st_changes(status_file, session_index)
    signal_date_objects = {date.fromisoformat(value): value for value in signal_days}
    historical_by_day = {
        value: events.get((day.year - 1, day.month), {})
        for day, value in signal_date_objects.items()
    }
    market_files = sorted(market_dir.glob("*.csv"))
    started = time.monotonic()
    for index, market_file in enumerate(market_files, start=1):
        if time.monotonic() - started > timeout_seconds:
            raise TimeoutError(f"R-21 eligible-universe scan exceeded {timeout_seconds} seconds")
        symbol = market_file.stem.zfill(6)
        with market_file.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                signal_day = row["date"]
                if signal_day not in signal_days:
                    continue
                day = date.fromisoformat(signal_day)
                source_events = historical_by_day[signal_day]
                source_dates = source_events.get(symbol)
                if not source_dates:
                    continue
                coverage = daily_coverage.setdefault(
                    signal_day,
                    {
                        "historical_event_symbols": len(source_events),
                        "observed_current_event_symbols": 0,
                        "eligible_current_event_symbols": 0,
                        "excluded_reasons": Counter(),
                    },
                )
                coverage["observed_current_event_symbols"] += 1
                reason = None
                listed_index = listing_indices.get(symbol)
                if listed_index is None:
                    reason = "listing_date_missing"
                elif session_index[day] - listed_index < 20:
                    reason = "listing_age_under_20_sessions"
                else:
                    st_flag = status_asof(st_changes.get(symbol), session_index[day])
                    if st_flag is None:
                        reason = "st_status_unknown"
                    elif st_flag:
                        reason = "st_security"
                try:
                    close = float(row["close"])
                except (TypeError, ValueError):
                    close = math.nan
                try:
                    volume = float(row["volume"])
                except (TypeError, ValueError):
                    volume = math.nan
                if reason is None and (not math.isfinite(close) or close <= 0):
                    reason = "invalid_close"
                if reason is None and math.isfinite(volume) and volume <= 0:
                    reason = "suspended_or_zero_volume"
                if reason is not None:
                    coverage["excluded_reasons"][reason] += 1
                    continue
                coverage["eligible_current_event_symbols"] += 1
                event_dates = sorted(source_dates)
                by_day[signal_day].append((symbol, len(event_dates), event_dates[-1]))
        if index % 500 == 0:
            print(f"scanned {index}/{len(market_files)} security files", flush=True)

    for signal_day, source_events in historical_by_day.items():
        coverage = daily_coverage.setdefault(
            signal_day,
            {
                "historical_event_symbols": len(source_events),
                "observed_current_event_symbols": 0,
                "eligible_current_event_symbols": 0,
                "excluded_reasons": Counter(),
            },
        )
        coverage["unobserved_or_suspended_event_symbols"] = (
            coverage["historical_event_symbols"] - coverage["observed_current_event_symbols"]
        )
        coverage["excluded_reasons"] = dict(coverage["excluded_reasons"])

    route_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for signal_day in sorted(signal_days):
        rows = sorted(
            by_day.get(signal_day, []),
            key=lambda item: (-item[1], -date.fromisoformat(item[2]).toordinal(), item[0]),
        )
        selected = rows[:100]
        counts[signal_day] = {"eligible": len(rows), "selected": len(selected)}
        path = route_dir / f"{signal_day.replace('-', '')}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "date",
                    "symbol",
                    "factor",
                    "factor_status",
                    "factor_version",
                    "score",
                    "rank",
                    "side",
                ]
            )
            for rank, (symbol, count, latest) in enumerate(selected, start=1):
                writer.writerow(
                    [signal_day, symbol, ROUTES[-1], "exploratory", "0.2.0", count, rank, "long"]
                )
    return counts, daily_coverage


def copy_baseline(source_dirs: dict[str, Path], route_root: Path, signal_days: set[str]):
    for route, source_dir in source_dirs.items():
        destination = route_root / route
        destination.mkdir(parents=True, exist_ok=True)
        source_days = {path.stem for path in source_dir.glob("*.csv")}
        expected_days = {day.replace("-", "") for day in signal_days}
        if source_days != expected_days:
            missing = sorted(expected_days - source_days)[:5]
            extra = sorted(source_days - expected_days)[:5]
            raise ValueError(
                f"{route} dates differ from R-10 dates. missing={missing}, extra={extra}"
            )
        for source in source_dir.glob("*.csv"):
            shutil.copy2(source, destination / source.name)


def load_listing_dates(reference_root: Path) -> dict[str, date]:
    result = {}
    stock_root = reference_root / "stock_basic"
    if not stock_root.is_dir():
        raise FileNotFoundError(f"Missing stock_basic reference directory: {stock_root}")
    for path in sorted(stock_root.glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            payload = json.load(stream)
        data = payload["response"]["data"]
        for values in data["items"]:
            row = dict(zip(data["fields"], values))
            symbol = str(row.get("symbol") or str(row.get("ts_code", ""))[:6]).zfill(6)
            listed = row.get("list_date")
            if symbol and listed:
                listed_day = date.fromisoformat(f"{listed[:4]}-{listed[4:6]}-{listed[6:8]}")
                if symbol in result and result[symbol] != listed_day:
                    raise ValueError(f"Conflicting listing dates for {symbol}")
                result[symbol] = listed_day
    return result


def load_st_changes(path: Path, session_index: dict[date, int]):
    changes = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            day = date.fromisoformat(row["date"])
            if day not in session_index:
                raise ValueError(f"ST transition outside market calendar: {day}")
            value = row["is_st"].lower()
            if value not in ("true", "false"):
                raise ValueError(f"Invalid PIT ST state for {row['symbol']} {day}")
            changes[row["symbol"].zfill(6)].append((session_index[day], value == "true"))
    return {symbol: sorted(values) for symbol, values in changes.items()}


def status_asof(changes, current_index):
    if not changes:
        return None
    positions = [item[0] for item in changes]
    position = bisect_right(positions, current_index) - 1
    return changes[position][1] if position >= 0 else None


def make_manifest(
    recall_root: Path,
    event_file: Path,
    status_file: Path,
    dataset_root: Path,
    source_dirs: dict[str, Path],
    counts: dict,
    coverage: dict,
):
    event_hash = hashlib.sha256(event_file.read_bytes()).hexdigest()
    status_hash = hashlib.sha256(status_file.read_bytes()).hexdigest()
    dataset_manifest = dataset_root / "manifest.json"
    candidate_code = Path(__file__).resolve()
    audit_code = (
        Path(__file__).resolve().parents[3]
        / "archive"
        / "legacy_scripts"
        / "r21_minute_limit_up_audit.py"
    )
    code_hash = hashlib.sha256(candidate_code.read_bytes() + audit_code.read_bytes()).hexdigest()
    source_manifests = [
        source_dir.parent.parent / "manifest.json" for source_dir in source_dirs.values()
    ]
    input_files = [
        {"path": str(event_file.resolve()), "sha256": event_hash},
        {"path": str(status_file.resolve()), "sha256": status_hash},
        {
            "path": str(dataset_manifest.resolve()),
            "sha256": hashlib.sha256(dataset_manifest.read_bytes()).hexdigest(),
        },
    ]
    input_files.extend(
        {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in source_manifests
    )
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=3
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        git_commit = None
    payload = {
        "schema_version": 2,
        "stage": "stage1",
        "run_id": recall_root.parent.name,
        "status": "complete",
        "configuration": {
            "route_versions": {"r21_same_month_limit_up": "0.2.1"},
            "source_window": "same calendar month in the previous natural year",
            "candidate_rule": "closed limit-up event count descending, latest event descending, symbol ascending, top 100, no fill",
            "future_labels_used_for_candidates": False,
            "coverage_limitation": "Historical event source includes observed PIT minute-derived stock-days only. Unobserved PIT-listed stock-days are not classified.",
        },
        "data_fingerprint": hashlib.sha256((event_hash + status_hash).encode()).hexdigest(),
        "config_fingerprint": hashlib.sha256(b"r21-same-month-limit-up-v0.2.1").hexdigest(),
        "code_fingerprint": code_hash,
        "git_commit": git_commit,
        "git_worktree_dirty": True,
        "input_files": input_files,
        "signal_days": len(counts),
        "candidate_counts": counts,
        "candidate_coverage": coverage,
        "labels_manifest_sha256": hashlib.sha256(
            (dataset_root / "manifest.json").read_bytes()
        ).hexdigest(),
    }
    (recall_root / "manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--market-dir", type=Path, required=True)
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--r18-holdings", type=Path, required=True)
    parser.add_argument("--r10-holdings", type=Path, required=True)
    parser.add_argument("--momentum-holdings", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=240)
    args = parser.parse_args(argv)
    if args.run_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing R-21 run: {args.run_root}")

    r10_days = {path.stem for path in args.r10_holdings.glob("*.csv")}
    if not r10_days:
        raise ValueError("R-10 holdings are empty")
    signal_days = {
        f"{stem[:4]}-{stem[4:6]}-{stem[6:]}"
        for stem in r10_days
        if date(int(stem[:4]), int(stem[4:6]), int(stem[6:])).year in range(2021, 2026)
    }
    if not signal_days:
        raise ValueError("No R-10 signal dates in 2021-2025")
    recall_root = args.run_root / "recall"
    holdings_root = recall_root / "holdings"
    copy_baseline(
        {
            BASELINE[0]: args.momentum_holdings,
            BASELINE[1]: args.r18_holdings,
            BASELINE[2]: args.r10_holdings,
        },
        holdings_root,
        signal_days,
    )
    counts, coverage = write_candidates(
        args.market_dir,
        args.status_file,
        args.reference_root,
        args.events,
        signal_days,
        holdings_root / ROUTES[-1],
        args.timeout_seconds,
    )
    source_dirs = {
        BASELINE[0]: args.momentum_holdings,
        BASELINE[1]: args.r18_holdings,
        BASELINE[2]: args.r10_holdings,
    }
    make_manifest(
        recall_root,
        args.events,
        args.status_file,
        args.dataset_root,
        source_dirs,
        counts,
        coverage,
    )
    diagnostics = args.run_root / "r21_candidate_diagnostics.csv"
    with diagnostics.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["signal_date", "eligible_count", "selected_count"]
        )
        writer.writeheader()
        for day, values in sorted(counts.items()):
            writer.writerow(
                {
                    "signal_date": day,
                    "eligible_count": values["eligible"],
                    "selected_count": values["selected"],
                }
            )
    report = compute_multi_route(
        args.run_root,
        args.run_root / "evaluations" / "multi_route_b500.csv",
        cap=500,
        dataset_root=args.dataset_root,
        baseline_routes=BASELINE,
        added_routes=(ROUTES[-1],),
    )
    print(f"frozen_days={len(signal_days)}")
    print(f"candidate_diagnostics={diagnostics.resolve()}")
    print(f"evaluation_report={report.resolve()}")


if __name__ == "__main__":
    raise SystemExit(main())
