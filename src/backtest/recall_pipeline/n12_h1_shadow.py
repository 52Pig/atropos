"""Capture one label-free H1 candidate snapshot from the daily TDX partitions."""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timezone
import hashlib
import json
import math
import bisect
from pathlib import Path
import shutil
import time
from zoneinfo import ZoneInfo

import pandas as pd

from .n12_h1_recall_route import (
    COMPONENTS,
    ROUTE,
    ROUTE_VERSION,
    _candidate_logic_sha256,
    _rank_day,
    _write_holdings,
)
from .r21_same_month_limit_up import (
    _load_trading_calendar,
    _trade_date,
    _iter_partition,
)
from .r21_shadow import _has_success_log
from .r21_same_month_limit_up import _load_listing_dates, _load_st_timeline, _st_status_on


HISTORY_SESSIONS = 121
BAR_FIELDS = ("date", "symbol", "high", "low", "close", "volume", "adj_factor")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")


def _extract_daily_bar(symbol: str, record: dict, day: date) -> dict | None:
    info = record.get("i") or {}
    if info.get("adjustment_basis_uses_future_actions") is not False:
        return None
    try:
        adjustment_factor = float(info["adjustment_weight"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(adjustment_factor) or adjustment_factor <= 0:
        return None
    rows = record.get("d") or []
    valid_rows = []
    for row in rows:
        if len(row) < 5 or not str(row[0]).startswith(day.strftime("%Y%m%d")):
            continue
        try:
            timestamp = str(row[0])
            close, high, low, volume = (float(row[index]) for index in (2, 3, 4, 5))
        except (TypeError, ValueError):
            continue
        if all(
            math.isfinite(value) and value > 0 for value in (close, high, low)
        ) and math.isfinite(volume):
            valid_rows.append((timestamp, close, high, low, volume))
    if not valid_rows or valid_rows[-1][0][-6:] < "150000":
        return None
    close = valid_rows[-1][1] / adjustment_factor
    high = max(row[2] for row in valid_rows) / adjustment_factor
    low = min(row[3] for row in valid_rows) / adjustment_factor
    volume = valid_rows[-1][4]
    if low <= 0 or high < low or not symbol.isdigit() or len(symbol) != 6:
        return None
    return {
        "date": day.isoformat(),
        "symbol": symbol,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "adj_factor": adjustment_factor,
    }


def _write_daily_snapshot(
    path: Path, rows: list[dict], source: Path, expected_source_hash: str
) -> dict:
    temporary = path.with_suffix(path.suffix + ".building")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=BAR_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda item: item["symbol"]))
    temporary.replace(path)
    source_hash = _sha256(source)
    if source_hash != expected_source_hash:
        raise ValueError(f"minute partition changed while deriving daily bars: {source}")
    metadata = {
        "date": _trade_date(source).isoformat(),
        "source_path": str(source.resolve()),
        "source_sha256": source_hash,
        "source_size_bytes": source.stat().st_size,
        "source_mtime_utc": datetime.fromtimestamp(
            source.stat().st_mtime, timezone.utc
        ).isoformat(),
        "daily_bars_path": str(path.resolve()),
        "daily_bars_sha256": _sha256(path),
        "daily_bars_count": len(rows),
        "adjustment_basis": "daily_adj_divided_by_first_adj",
        "adjustment_basis_uses_future_actions": False,
    }
    path.with_suffix(".manifest.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


def _load_or_create_daily_snapshot(day: date, partition_root: Path, bars_root: Path) -> dict:
    key = f"{day:%Y%m%d}"
    bars_path = bars_root / f"{key}.csv"
    metadata_path = bars_root / f"{key}.manifest.json"
    if bars_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("date") != day.isoformat() or metadata.get("daily_bars_sha256") != _sha256(
            bars_path
        ):
            raise ValueError(f"immutable H1 daily snapshot fingerprint mismatch for {day}")
        return metadata
    if bars_path.exists() or metadata_path.exists():
        raise FileExistsError(f"incomplete H1 daily snapshot for {day}")
    partition = partition_root / f"hs_quant_base_{key}.json"
    if not partition.is_file():
        raise FileNotFoundError(
            f"minute partition is missing for H1 history date {day}: {partition}"
        )
    source_hash = _sha256(partition)
    rows = []
    for raw_symbol, record in _iter_partition(partition):
        symbol = str(raw_symbol)[:6].zfill(6)
        daily_bar = _extract_daily_bar(symbol, record, day)
        if daily_bar is not None:
            rows.append(daily_bar)
    if not rows:
        raise ValueError(f"no verified daily bars were derived for H1 history date {day}")
    return _write_daily_snapshot(bars_path, rows, partition, source_hash)


def _history_panel(snapshot_paths: list[Path], signal_day: date) -> pd.DataFrame:
    frames = [pd.read_csv(path, dtype={"date": str, "symbol": str}) for path in snapshot_paths]
    panel = pd.concat(frames, ignore_index=True)
    for column in ("high", "low", "close", "volume", "adj_factor"):
        panel[column] = pd.to_numeric(panel[column], errors="coerce")
    panel = panel.sort_values(["symbol", "date"], kind="mergesort")
    panel["prev_close"] = panel.groupby("symbol", sort=False)["close"].shift(1)
    signal_rows = []
    for symbol, bars in panel.groupby("symbol", sort=False):
        if bars["date"].eq(signal_day.isoformat()).sum() != 1:
            continue
        features = _features_for_shadow(bars)
        row = features[features["date"].dt.date.eq(signal_day)]
        if not row.empty:
            record = {"symbol": symbol, "volume": row.iloc[0]["volume"]}
            record.update({name: row.iloc[0][name] for name in COMPONENTS})
            signal_rows.append(record)
    return pd.DataFrame(signal_rows)


def _features_for_shadow(bars: pd.DataFrame) -> pd.DataFrame:
    from .n12_h1_recall_route import _features

    return _features(bars)


def run_shadow(
    *,
    current_partition_root: Path,
    calendar_path: Path,
    status_path: Path,
    listing_root: Path,
    output_root: Path,
    signal_day: date | None = None,
    history_sessions: int = HISTORY_SESSIONS,
    timeout_seconds: float = 10800,
) -> Path | None:
    signal_day = signal_day or datetime.now(ZoneInfo("Asia/Shanghai")).date()
    if history_sessions < 61 or timeout_seconds <= 0:
        raise ValueError("H1 shadow requires at least 61 sessions and a positive timeout")
    calendar = _load_trading_calendar(calendar_path)
    listing_dates, _ = _load_listing_dates(listing_root)
    st_timeline, _ = _load_st_timeline(status_path)
    calendar_index = {day: index for index, day in enumerate(calendar)}
    if signal_day not in set(calendar):
        return None
    sessions = [day for day in calendar if day <= signal_day][-history_sessions:]
    if not sessions or sessions[-1] != signal_day:
        raise ValueError(f"H1 shadow calendar does not cover {signal_day}")
    current_partition = current_partition_root / f"hs_quant_base_{signal_day:%Y%m%d}.json"
    if not current_partition.is_file():
        raise FileNotFoundError(f"Today's H1 minute partition is missing: {current_partition}")
    output_root = output_root.resolve()
    progress_log = output_root / "logs" / f"{signal_day:%Y%m%d}.log"
    _log(progress_log, f"started H1 shadow with {history_sessions} source sessions")
    bars_root = output_root / "market_bars"
    run_id = f"{signal_day:%Y%m%d}_{datetime.now(timezone.utc):%H%M%SZ}"
    run_root = output_root / "runs" / run_id
    if run_root.exists():
        raise FileExistsError(run_root)
    for previous_run in (output_root / "runs").glob("*/recall/manifest.json"):
        previous_manifest = json.loads(previous_run.read_text(encoding="utf-8"))
        if previous_manifest.get("signal_date") == signal_day.isoformat():
            raise FileExistsError(f"H1 shadow already has a candidate for {signal_day}")
    started = time.monotonic()
    input_manifests = []
    snapshot_paths = []
    for index, day in enumerate(sessions, 1):
        if time.monotonic() - started > timeout_seconds:
            raise TimeoutError(f"H1 shadow exceeded {timeout_seconds} seconds")
        metadata = _load_or_create_daily_snapshot(day, current_partition_root, bars_root)
        input_manifests.append(metadata)
        snapshot_paths.append(bars_root / f"{day:%Y%m%d}.csv")
        if index % 20 == 0:
            message = f"history {index}/{len(sessions)} sessions"
            _log(progress_log, message)
            print(f"H1 shadow {message}", flush=True)

    market_rows = _history_panel(snapshot_paths, signal_day)
    eligible_rows = []
    rejected = {}
    for row in market_rows.to_dict("records"):
        symbol = row["symbol"]
        st_status = _st_status_on(st_timeline, symbol, signal_day)
        listed = listing_dates.get(symbol)
        first_session = bisect.bisect_left(calendar, listed) if listed is not None else None
        age = calendar_index[signal_day] - first_session if first_session is not None else None
        reason = None
        if st_status is None:
            reason = "unknown_st_status"
        elif st_status:
            reason = "st"
        elif not math.isfinite(float(row["volume"])) or float(row["volume"]) <= 0:
            reason = "zero_volume"
        elif age is None or age < 20:
            reason = "young_or_unknown_listing_age"
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        eligible_rows.append(row)
    ranked = _rank_day(eligible_rows, 100)
    if not ranked:
        raise ValueError(f"H1 shadow generated no candidates for {signal_day}")
    recall_root = run_root / "recall"
    _write_holdings(
        recall_root / "holdings" / ROUTE / f"{signal_day:%Y%m%d}.csv", signal_day, ranked
    )
    candidate_path = recall_root / "holdings" / ROUTE / f"{signal_day:%Y%m%d}.csv"

    snapshot_path = run_root / "input_snapshot" / current_partition.name
    snapshot_path.parent.mkdir(parents=True)
    shutil.copy2(current_partition, snapshot_path)
    current_hash = _sha256(current_partition)
    if current_hash != _sha256(snapshot_path):
        raise ValueError("H1 current-day input snapshot hash mismatch")
    calendar_snapshot_path = run_root / "input_snapshot" / calendar_path.name
    shutil.copy2(calendar_path, calendar_snapshot_path)
    calendar_hash = _sha256(calendar_path)
    if calendar_hash != _sha256(calendar_snapshot_path):
        raise ValueError("H1 trading-calendar snapshot hash mismatch")
    log_path = (
        current_partition_root.parent
        / "scheduler"
        / "logs"
        / f"quant-minute-{signal_day:%Y%m%d}-retry.log"
    )
    evidence = (
        "local_file_mtime_with_success_log" if _has_success_log(log_path) else "local_file_mtime"
    )
    catalog = [{"name": ROUTE, "version": ROUTE_VERSION, "status": "shadow", "backtests": {}}]
    (recall_root / "factor_catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "schema_version": 1,
        "stage": "forward_shadow",
        "status": "complete",
        "shadow_status": "shadow_candidate",
        "run_id": run_id,
        "route": ROUTE,
        "route_version": ROUTE_VERSION,
        "signal_date": signal_day.isoformat(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_available_at_utc": datetime.fromtimestamp(
            current_partition.stat().st_mtime, timezone.utc
        ).isoformat(),
        "availability_evidence": evidence,
        "availability_log_path": str(log_path) if evidence.endswith("success_log") else None,
        "snapshot_partition_path": str(snapshot_path.resolve()),
        "snapshot_partition_sha256": current_hash,
        "calendar_snapshot_path": str(calendar_snapshot_path.resolve()),
        "calendar_snapshot_sha256": calendar_hash,
        "history_sessions": len(sessions),
        "universe_filters": [
            "PIT ST false",
            "positive volume",
            "20 listing sessions",
            "known PIT status",
        ],
        "universe_rejection_counts": rejected,
        "history_daily_bar_snapshots": input_manifests,
        "candidate_sha256": _sha256(candidate_path),
        "candidate_count": len(ranked),
        "candidate_logic_sha256": _candidate_logic_sha256(),
        "labels_read": False,
        "baselines_read": False,
        "published": False,
        "note": "No labels, baseline outputs, or account simulation were used.",
    }
    (recall_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    coverage = {
        "signal_date": signal_day.isoformat(),
        "universe_with_history": int(len(market_rows)),
        "selected_count": len(ranked),
        "history_sessions": len(sessions),
    }
    with (recall_root / "coverage.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(coverage))
        writer.writeheader()
        writer.writerow(coverage)
    _log(progress_log, f"completed run={run_id} candidate_count={len(ranked)}")
    return run_root


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current-partition-root", type=Path, required=True)
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--status-path", type=Path, required=True)
    parser.add_argument("--listing-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--signal-date", type=date.fromisoformat)
    parser.add_argument("--history-sessions", type=int, default=HISTORY_SESSIONS)
    parser.add_argument("--timeout-seconds", type=float, default=10800)
    args = parser.parse_args(argv)
    try:
        result = run_shadow(
            current_partition_root=args.current_partition_root,
            calendar_path=args.calendar,
            status_path=args.status_path,
            listing_root=args.listing_root,
            output_root=args.output_root,
            signal_day=args.signal_date,
            history_sessions=args.history_sessions,
            timeout_seconds=args.timeout_seconds,
        )
    except Exception as error:
        error_date = args.signal_date or datetime.now(ZoneInfo("Asia/Shanghai")).date()
        _log(args.output_root.resolve() / "logs" / f"{error_date:%Y%m%d}.log", f"failed {error!r}")
        raise
    print(result if result else "No trading session on the requested signal date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
