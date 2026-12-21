"""Audit R-22 rolling-window input coverage without reading future labels."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


WINDOWS = {
    "F005": 9,
    "F006": 12,
    "F007": 15,
    "F008": 22,
    "F009": 4,
    "F010": 15,
}


def complete_windows(valid: np.ndarray, window: int) -> np.ndarray:
    counts = np.convolve(valid.astype(np.int16), np.ones(window, dtype=np.int16), mode="full")
    complete = np.zeros(len(valid), dtype=bool)
    complete[window - 1 :] = counts[window - 1 : len(valid)] == window
    return complete


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--market-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-date", default="2021-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    args = parser.parse_args()

    reference_path = args.market_dir / "000001.csv"
    reference = pd.read_csv(reference_path, usecols=["date"])
    calendar = pd.DatetimeIndex(pd.to_datetime(reference["date"], errors="raise")).sort_values()
    if calendar.has_duplicates:
        raise ValueError("reference calendar has duplicate dates")
    date_to_position = pd.Series(np.arange(len(calendar)), index=calendar)
    signal_mask = (calendar >= args.start_date) & (calendar <= args.end_date)
    signal_dates = calendar[signal_mask]
    if not len(signal_dates):
        raise ValueError("signal interval has no dates in the reference calendar")

    counts = {name: np.zeros(len(signal_dates), dtype=np.int32) for name in WINDOWS}
    totals = {name: 0 for name in WINDOWS}
    annual = {name: {} for name in WINDOWS}
    zero_volume_rows = 0
    files = sorted(args.market_dir.glob("*.csv"))
    started = time.perf_counter()
    for file_index, file_path in enumerate(files, start=1):
        frame = pd.read_csv(
            file_path,
            usecols=["date", "open", "high", "low", "close", "volume", "amount", "adj_factor"],
        )
        dates = pd.DatetimeIndex(pd.to_datetime(frame["date"], errors="raise"))
        if dates.has_duplicates:
            raise ValueError(f"duplicate dates in {file_path.name}")
        positions = date_to_position.reindex(dates)
        if positions.isna().any():
            raise ValueError(f"dates outside reference calendar in {file_path.name}")

        arrays = {
            name: pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64)
            for name in ("open", "high", "low", "close", "volume", "amount", "adj_factor")
        }
        valid_open_close = (
            np.isfinite(arrays["open"])
            & np.isfinite(arrays["close"])
            & (arrays["open"] > 0)
            & (arrays["close"] > 0)
            & np.isfinite(arrays["adj_factor"])
            & (arrays["adj_factor"] > 0)
        )
        valid_high_low = (
            np.isfinite(arrays["high"])
            & np.isfinite(arrays["low"])
            & (arrays["high"] > 0)
            & (arrays["low"] > 0)
            & np.isfinite(arrays["adj_factor"])
            & (arrays["adj_factor"] > 0)
        )
        valid_low = np.isfinite(arrays["low"]) & (arrays["low"] > 0)
        valid_high = np.isfinite(arrays["high"]) & (arrays["high"] > 0)
        valid_volume = np.isfinite(arrays["volume"]) & (arrays["volume"] >= 0)
        valid_amount = np.isfinite(arrays["amount"]) & (arrays["amount"] >= 0)
        zero_volume_rows += int(np.count_nonzero(valid_volume & (arrays["volume"] == 0)))

        aligned_open_close_valid = np.zeros(len(calendar), dtype=bool)
        aligned_high_low_valid = np.zeros(len(calendar), dtype=bool)
        aligned_low_valid = np.zeros(len(calendar), dtype=bool)
        aligned_high_valid = np.zeros(len(calendar), dtype=bool)
        aligned_volume_valid = np.zeros(len(calendar), dtype=bool)
        aligned_amount_valid = np.zeros(len(calendar), dtype=bool)
        idx = positions.to_numpy(dtype=np.int64)
        aligned_open_close_valid[idx] = valid_open_close
        aligned_high_low_valid[idx] = valid_high_low
        aligned_low_valid[idx] = valid_low
        aligned_high_valid[idx] = valid_high
        aligned_volume_valid[idx] = valid_volume
        aligned_amount_valid[idx] = valid_amount

        factor_valid = {
            "F005": np.zeros(len(calendar), dtype=bool),
            "F006": complete_windows(aligned_open_close_valid, WINDOWS["F006"]),
            "F007": complete_windows(aligned_volume_valid & aligned_amount_valid, WINDOWS["F007"])
            & aligned_low_valid,
            "F008": complete_windows(aligned_low_valid, WINDOWS["F008"]) & aligned_amount_valid,
            "F009": complete_windows(aligned_high_low_valid, WINDOWS["F009"]),
            "F010": complete_windows(aligned_high_valid, WINDOWS["F010"]),
        }
        signal_positions = np.flatnonzero(signal_mask)
        for name, valid in factor_valid.items():
            selected = valid[signal_positions]
            totals[name] += int(selected.sum())
            counts[name] += selected.astype(np.int32)
        if file_index % 500 == 0 or file_index == len(files):
            elapsed = time.perf_counter() - started
            print(f"processed {file_index}/{len(files)} stock files in {elapsed:.1f}s", flush=True)

    for name, per_date in counts.items():
        if name == "F005":
            annual[name] = {"status": "not auditable: total_mv is absent from daily_market CSV"}
            continue
        by_year = {}
        for year in range(pd.Timestamp(args.start_date).year, pd.Timestamp(args.end_date).year + 1):
            year_mask = signal_dates.year == year
            values = per_date[year_mask]
            by_year[str(year)] = {
                "signal_dates": int(year_mask.sum()),
                "dates_with_any_complete_rows": int(np.count_nonzero(values)),
                "complete_stock_days": int(values.sum()),
                "mean_complete_stocks_per_date": float(values.mean()) if len(values) else 0.0,
                "minimum_complete_stocks_per_date": int(values.min()) if len(values) else 0,
            }
        annual[name] = by_year

    result = {
        "audit": "R-22 label-free formula-window input coverage",
        "labels_read": False,
        "market_dir": str(args.market_dir.resolve()),
        "calendar_source": str(reference_path.resolve()),
        "signal_period": [args.start_date, args.end_date],
        "calendar_days": int(len(calendar)),
        "signal_dates": int(len(signal_dates)),
        "stock_files": len(files),
        "zero_volume_rows": zero_volume_rows,
        "f005_market_value": "not auditable from daily_market CSV because total_mv is absent",
        "window_input_rows": {
            name: (value if name != "F005" else None) for name, value in totals.items()
        },
        "annual": annual,
        "pit_availability_and_provider_revisions": "not established by this coverage audit",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
