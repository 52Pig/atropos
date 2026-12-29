"""Reconstruct ordinary A-share limit-up events from PIT minute-derived bars."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


CHINEXT_REFORM = date(2020, 8, 24)
BSE_START = date(2021, 11, 15)
MAIN_BOARD_REFORM = date(2023, 4, 10)
BENCHMARK = "000300"


def cents(value: float) -> Optional[int]:
    if not np.isfinite(value):
        return None
    return int((Decimal(str(value)) * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def upper_limit_cents(reference: int, percent: int) -> int:
    return max(reference + 1, (reference * (100 + percent) + 50) // 100)


def limit_rule(code: str, trade_day: date, listing_age: Optional[int], is_st: Optional[bool]):
    if code == BENCHMARK:
        return "not_applicable", None, "benchmark"
    if is_st is None:
        return "unknown", None, "st_status_unknown"
    if code.startswith(("200", "900")):
        return "not_applicable", None, "non_a_share_code"

    if code.startswith(("688", "689")):
        if listing_age is not None and listing_age < 5:
            return "not_applicable", None, "star_ipo_no_limit_period"
        percent = 20
    elif code.startswith("30"):
        if trade_day >= CHINEXT_REFORM and listing_age is not None and listing_age < 5:
            return "not_applicable", None, "chinext_ipo_no_limit_period"
        if trade_day < CHINEXT_REFORM and listing_age == 0:
            return "not_applicable", None, "pre_reform_ipo_special_first_day"
        percent = 20 if trade_day >= CHINEXT_REFORM else 10
    elif code.startswith(("4", "8", "43", "83", "87", "92")):
        if trade_day < BSE_START:
            return "not_applicable", None, "pre_bse_code_regime"
        if listing_age == 0:
            return "not_applicable", None, "bse_ipo_first_day"
        percent = 30
    elif code.startswith(("60", "00")):
        if trade_day >= MAIN_BOARD_REFORM and listing_age is not None and listing_age < 5:
            return "not_applicable", None, "main_board_ipo_no_limit_period"
        if trade_day < MAIN_BOARD_REFORM and listing_age == 0:
            return "not_applicable", None, "pre_reform_ipo_special_first_day"
        percent = 10
    else:
        return "unknown", None, "unmapped_board"

    if is_st and percent == 10:
        percent = 5
    return "limit", percent, "date_aware_board_rule"


def load_status_changes(path: Path, date_index: Dict[str, int]):
    frame = pd.read_csv(path, dtype=str)
    if frame.duplicated(["symbol", "date"]).any():
        raise ValueError("PIT ST transition file contains duplicate symbol/date rows")
    frame["session_index"] = frame["date"].map(date_index)
    flags = frame["is_st"].str.lower().map({"true": True, "false": False})
    if frame["session_index"].isna().any() or flags.isna().any():
        raise ValueError("PIT ST transition row has an unknown date or status")
    frame["is_st"] = flags
    result = {}
    for symbol, rows in frame.groupby("symbol", sort=False):
        rows = rows.sort_values("session_index")
        result[str(symbol).zfill(6)] = (
            rows["session_index"].to_numpy(dtype=np.int32),
            rows["is_st"].to_numpy(dtype=bool),
        )
    return result


def status_asof(changes, row_indices: np.ndarray) -> List[Optional[bool]]:
    if changes is None:
        return [None] * len(row_indices)
    dates, flags = changes
    positions = np.searchsorted(dates, row_indices, side="right") - 1
    return [bool(flags[index]) if index >= 0 else None for index in positions]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--daily-dir", type=Path, required=True)
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-date", default="2020-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--timeout-seconds", type=float, default=300)
    args = parser.parse_args()
    if args.timeout_seconds <= 0:
        raise ValueError("timeout-seconds must be positive")

    manifest_path = args.daily_dir.parent / "pit_conversion_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    minute_fields = set(manifest["conversion"]["minute_fields"])
    if not {"timestamp", "open", "high", "low", "close"}.issubset(minute_fields):
        raise ValueError("conversion manifest does not include minute OHLC fields")
    if "future_actions=false" not in manifest["conversion"]["adjustment_weight"]:
        raise ValueError("conversion manifest does not establish dated adjustment weights")

    reference_path = args.daily_dir / "000001.csv"
    reference = pd.read_csv(reference_path, usecols=["date"])
    calendar = pd.DatetimeIndex(pd.to_datetime(reference["date"], errors="raise")).sort_values()
    if calendar.has_duplicates:
        raise ValueError("reference daily calendar contains duplicate dates")
    calendar_strings = [day.strftime("%Y-%m-%d") for day in calendar]
    calendar_dates = [day.date() for day in calendar]
    manifest_dates = [
        Path(partition["path"]).stem[-8:]
        for partition in manifest["partitions"]
        if Path(partition["path"]).suffix == ".json"
    ]
    if manifest_dates != [value.replace("-", "") for value in calendar_strings]:
        raise ValueError("daily calendar does not match the PIT minute conversion manifest")
    date_index = {value: index for index, value in enumerate(calendar_strings)}
    statuses = load_status_changes(args.status_file, date_index)
    full_manifest_interval = (
        args.start_date <= manifest["period"][0] and args.end_date >= manifest["period"][1]
    )
    files = sorted(args.daily_dir.glob("*.csv"))
    counts = Counter()
    reasons = Counter()
    annual = defaultdict(Counter)
    monthly = defaultdict(Counter)
    annual_reasons = defaultdict(Counter)
    monthly_reasons = defaultdict(Counter)
    previous_close_validation = Counter()
    previous_close_differences = Counter()
    unknown_examples = []
    closed_events = []
    symbol_files = 0
    started = time.perf_counter()
    examples = []

    for file_number, file_path in enumerate(files, start=1):
        if time.perf_counter() - started > args.timeout_seconds:
            raise TimeoutError(f"R-21 limit-up audit exceeded {args.timeout_seconds} seconds")
        code = file_path.stem.zfill(6)
        frame = pd.read_csv(
            file_path,
            usecols=["date", "high", "close", "prev_close", "adj_factor"],
        )
        if frame["date"].duplicated().any():
            raise ValueError(f"duplicate daily rows for {code}")
        indices_series = frame["date"].map(date_index)
        if indices_series.isna().any():
            raise ValueError(f"daily rows outside reference calendar for {code}")
        indices = indices_series.to_numpy(dtype=np.int32)
        if not len(indices):
            continue
        symbol_files += 1
        first_observed = int(indices.min())
        st_flags = status_asof(statuses.get(code), indices)
        high_values = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=np.float64)
        close_values = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=np.float64)
        previous_values = pd.to_numeric(frame["prev_close"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        adjustment_values = pd.to_numeric(frame["adj_factor"], errors="coerce").to_numpy(
            dtype=np.float64
        )

        for row_index, calendar_index in enumerate(indices):
            day = calendar_dates[int(calendar_index)]
            if day < date.fromisoformat(args.start_date) or day > date.fromisoformat(args.end_date):
                continue
            age = None if first_observed == 0 else int(calendar_index - first_observed)
            state, percent, reason = limit_rule(code, day, age, st_flags[row_index])
            if state == "limit":
                supplied_reference = cents(previous_values[row_index])
                reconstructed_reference = None
                if row_index > 0:
                    prior_close = close_values[row_index - 1]
                    prior_factor = adjustment_values[row_index - 1]
                    current_factor = adjustment_values[row_index]
                    if (
                        np.isfinite(prior_close)
                        and prior_close > 0
                        and np.isfinite(prior_factor)
                        and prior_factor > 0
                        and np.isfinite(current_factor)
                        and current_factor > 0
                    ):
                        reconstructed_reference = cents(prior_close * prior_factor / current_factor)
                if supplied_reference is not None and supplied_reference > 0:
                    reference_cents = supplied_reference
                    if reconstructed_reference is not None:
                        difference = abs(supplied_reference - reconstructed_reference)
                        previous_close_differences[difference] += 1
                        previous_close_validation["comparable"] += 1
                        if difference == 0:
                            previous_close_validation["exact_cents_match"] += 1
                elif reconstructed_reference is not None and reconstructed_reference > 0:
                    reference_cents = reconstructed_reference
                    reason = "derived_previous_close_from_adjustment_factors"
                else:
                    reference_cents = None
                high_cents = cents(high_values[row_index])
                close_cents = cents(close_values[row_index])
                if reference_cents is None or reference_cents <= 0:
                    state, reason = "unknown", "invalid_previous_close"
                elif high_cents is None or close_cents is None or high_cents < close_cents:
                    state, reason = "unknown", "invalid_ohlc"
                else:
                    limit_cents = upper_limit_cents(reference_cents, int(percent))
                    if high_cents > limit_cents + 1 or close_cents > limit_cents + 1:
                        state, reason = (
                            "not_applicable",
                            "observed_price_exceeds_normal_limit_exception",
                        )
                    elif high_cents > limit_cents or close_cents > limit_cents:
                        state, reason = "unknown", "price_above_synthesized_limit"
                    elif close_cents == limit_cents:
                        state, reason = "closed_limit_up", reason
                    elif high_cents == limit_cents:
                        state, reason = "touched_limit_up", reason
                    else:
                        state, reason = "not_limit_up", reason

            counts[state] += 1
            reasons[reason] += 1
            if state == "unknown" and len(unknown_examples) < 30:
                unknown_examples.append(
                    {
                        "symbol": code,
                        "date": day.isoformat(),
                        "reason": reason,
                        "close": float(close_values[row_index]),
                        "high": float(high_values[row_index]),
                        "prev_close": float(previous_values[row_index]),
                        "adj_factor": float(adjustment_values[row_index]),
                        "is_st": st_flags[row_index],
                    }
                )
            annual[str(day.year)][state] += 1
            monthly[day.strftime("%Y-%m")][state] += 1
            annual_reasons[str(day.year)][reason] += 1
            monthly_reasons[day.strftime("%Y-%m")][reason] += 1
            if state == "closed_limit_up":
                closed_events.append({"symbol": code, "date": day.isoformat()})
            if code == "002163" and day == date(2025, 12, 19):
                examples.append(
                    {
                        "symbol": code,
                        "date": day.isoformat(),
                        "state": state,
                        "reason": reason,
                        "close": float(close_values[row_index]),
                        "high": float(high_values[row_index]),
                        "prev_close": float(previous_values[row_index]),
                        "adj_factor": float(adjustment_values[row_index]),
                        "is_st": st_flags[row_index],
                    }
                )

        if file_number % 500 == 0 or file_number == len(files):
            elapsed = time.perf_counter() - started
            print(f"processed {file_number}/{len(files)} files in {elapsed:.1f}s", flush=True)

    observed_stock_days = int(sum(counts.values()))
    if full_manifest_interval:
        expected_rows = manifest["stock_days"] + manifest["benchmark_days"]
        if observed_stock_days != expected_rows:
            raise ValueError("daily-market row count does not match the conversion manifest")

    result = {
        "audit": "R-21 synthetic limit-up events from PIT minute-derived daily bars",
        "labels_read": False,
        "minute_source": manifest["source"],
        "conversion_manifest": str(manifest_path.resolve()),
        "conversion_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "minute_fields": sorted(minute_fields),
        "partition_count": len(manifest_dates),
        "conversion_stock_days": manifest["stock_days"],
        "benchmark_days": manifest["benchmark_days"],
        "status_file_sha256": hashlib.sha256(args.status_file.read_bytes()).hexdigest(),
        "daily_dir": str(args.daily_dir.resolve()),
        "status_file": str(args.status_file.resolve()),
        "signal_period": [args.start_date, args.end_date],
        "calendar_days": len(calendar),
        "stock_files": symbol_files,
        "observed_stock_days": int(sum(counts.values())),
        "classification_counts": dict(counts),
        "rule_reason_counts": dict(reasons),
        "annual": {key: dict(value) for key, value in annual.items()},
        "monthly": {key: dict(value) for key, value in monthly.items()},
        "annual_reasons": {key: dict(value) for key, value in annual_reasons.items()},
        "monthly_reasons": {key: dict(value) for key, value in monthly_reasons.items()},
        "previous_close_validation": {
            "counts": dict(previous_close_validation),
            "absolute_difference_cents": dict(previous_close_differences),
        },
        "unknown_examples": unknown_examples,
        "closed_limit_up_events": closed_events,
        "example_checks": examples,
        "limitations": [
            "unobserved stock-days are not represented in daily_market CSV and are not classified here",
            "rule-derived events have not yet been compared with an independent official limit-price source",
            "exceptional relisting and trading-resumption regimes require separate verification",
            "a calculated event set is not yet an approved R-21 candidate or performance result",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "signal_period": result["signal_period"],
                "partition_count": result["partition_count"],
                "observed_stock_days": result["observed_stock_days"],
                "classification_counts": result["classification_counts"],
                "closed_limit_up_event_count": len(closed_events),
                "labels_read": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
