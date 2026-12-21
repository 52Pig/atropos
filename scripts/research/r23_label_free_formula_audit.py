"""Compare R-23 raw and coefficient-of-variation scores without labels."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


WINDOWS = (1, 5, 10, 20, 60, 120)
FIELDS = ("close", "volume", "amount")


def rolling_mean(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(values) & (values > 0)
    counts = np.convolve(valid.astype(np.int16), np.ones(window, dtype=np.int16), mode="full")
    sums = np.convolve(np.nan_to_num(values, nan=0.0), np.ones(window), mode="full")
    means = np.full(len(values), np.nan, dtype=np.float64)
    rolling_sums = np.zeros(len(values), dtype=np.float64)
    complete = np.zeros(len(values), dtype=bool)
    complete[window - 1 :] = counts[window - 1 : len(values)] == window
    rolling_sums[window - 1 :] = sums[window - 1 : len(values)]
    means[complete] = rolling_sums[complete] / window
    return means, complete


def rank_correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    left_rank = pd.Series(left).rank(method="average").to_numpy(dtype=np.float64)
    right_rank = pd.Series(right).rank(method="average").to_numpy(dtype=np.float64)
    if np.std(left_rank) == 0 or np.std(right_rank) == 0:
        return None
    return float(np.corrcoef(left_rank, right_rank)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--market-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-date", default="2021-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    args = parser.parse_args()

    files = sorted(args.market_dir.glob("*.csv"))
    if not files:
        raise ValueError(f"no daily-market CSV files found in {args.market_dir}")
    reference = pd.read_csv(args.market_dir / "000001.csv", usecols=["date"])
    calendar = pd.DatetimeIndex(pd.to_datetime(reference["date"], errors="raise")).sort_values()
    if calendar.has_duplicates:
        raise ValueError("reference calendar has duplicate dates")
    date_to_position = pd.Series(np.arange(len(calendar)), index=calendar)
    signal_mask = (calendar >= args.start_date) & (calendar <= args.end_date)
    signal_dates = calendar[signal_mask]
    signal_positions = np.flatnonzero(signal_mask)
    if not len(signal_positions):
        raise ValueError("signal interval has no dates in the reference calendar")

    scores = {
        field: {
            version: np.full((len(files), len(signal_dates)), np.nan, dtype=np.float32)
            for version in ("raw", "cv")
        }
        for field in FIELDS
    }
    current_values = {
        field: np.full((len(files), len(signal_dates)), np.nan, dtype=np.float32)
        for field in FIELDS
    }
    zero_volume_rows = 0
    started = time.perf_counter()

    for stock_index, file_path in enumerate(files, start=1):
        frame = pd.read_csv(
            file_path,
            usecols=["date", "close", "volume", "amount", "adj_factor"],
        )
        dates = pd.DatetimeIndex(pd.to_datetime(frame["date"], errors="raise"))
        if dates.has_duplicates:
            raise ValueError(f"duplicate dates in {file_path.name}")
        positions = date_to_position.reindex(dates)
        if positions.isna().any():
            raise ValueError(f"dates outside reference calendar in {file_path.name}")
        indices = positions.to_numpy(dtype=np.int64)
        adjustment_factor = pd.to_numeric(frame["adj_factor"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        aligned_factor = np.full(len(calendar), np.nan, dtype=np.float64)
        aligned_factor[indices] = adjustment_factor

        for field in FIELDS:
            observed = pd.to_numeric(frame[field], errors="coerce").to_numpy(dtype=np.float64)
            level_aligned = np.full(len(calendar), np.nan, dtype=np.float64)
            level_aligned[indices] = observed
            current_values[field][stock_index - 1] = level_aligned[signal_positions]
            if field == "close":
                observed = observed * adjustment_factor
            aligned = np.full(len(calendar), np.nan, dtype=np.float64)
            aligned[indices] = observed
            if field == "volume":
                zero_volume_rows += int(np.count_nonzero(np.isfinite(observed) & (observed == 0)))

            moving_averages = []
            complete_windows = []
            for window in WINDOWS:
                average, complete = rolling_mean(aligned, window)
                moving_averages.append(average[signal_positions])
                complete_windows.append(complete[signal_positions])
            ma_matrix = np.vstack(moving_averages)
            valid = np.logical_and.reduce(complete_windows)
            dispersion = np.std(ma_matrix, axis=0, ddof=1)
            mean_level = np.mean(ma_matrix, axis=0)
            valid &= np.isfinite(dispersion) & np.isfinite(mean_level) & (mean_level > 0)
            if field == "close":
                signal_factor = aligned_factor[signal_positions]
                valid &= np.isfinite(signal_factor) & (signal_factor > 0)
                dispersion_on_signal_basis = dispersion / signal_factor
            else:
                dispersion_on_signal_basis = dispersion
            raw = -np.log1p(dispersion_on_signal_basis)
            cv = -dispersion / mean_level
            scores[field]["raw"][stock_index - 1, valid] = raw[valid]
            scores[field]["cv"][stock_index - 1, valid] = cv[valid]

        if stock_index % 500 == 0 or stock_index == len(files):
            elapsed = time.perf_counter() - started
            print(f"processed {stock_index}/{len(files)} stock files in {elapsed:.1f}s", flush=True)

    report = {}
    years = signal_dates.year
    for field in FIELDS:
        raw_matrix = scores[field]["raw"]
        cv_matrix = scores[field]["cv"]
        counts = np.isfinite(raw_matrix).sum(axis=0)
        overlaps = []
        correlations = {"raw_vs_level": [], "cv_vs_level": []}
        for date_index in range(len(signal_dates)):
            raw_day = raw_matrix[:, date_index]
            cv_day = cv_matrix[:, date_index]
            level_day = current_values[field][:, date_index]
            raw_valid = np.flatnonzero(np.isfinite(raw_day))
            cv_valid = np.flatnonzero(np.isfinite(cv_day))
            raw_order = raw_valid[np.argsort(-raw_day[raw_valid], kind="stable")[:100]]
            cv_order = cv_valid[np.argsort(-cv_day[cv_valid], kind="stable")[:100]]
            union_size = max(len(raw_order), len(cv_order))
            overlaps.append(
                len(np.intersect1d(raw_order, cv_order)) / union_size if union_size else 0.0
            )
            raw_corr_mask = np.isfinite(raw_day) & np.isfinite(level_day)
            cv_corr_mask = np.isfinite(cv_day) & np.isfinite(level_day)
            if raw_corr_mask.sum() >= 2:
                correlation = rank_correlation(raw_day[raw_corr_mask], level_day[raw_corr_mask])
                if correlation is not None:
                    correlations["raw_vs_level"].append(correlation)
            if cv_corr_mask.sum() >= 2:
                correlation = rank_correlation(cv_day[cv_corr_mask], level_day[cv_corr_mask])
                if correlation is not None:
                    correlations["cv_vs_level"].append(correlation)

        annual = {}
        for year in sorted(set(years)):
            year_mask = years == year
            annual[str(year)] = {
                "signal_dates": int(year_mask.sum()),
                "complete_stock_days": int(counts[year_mask].sum()),
                "mean_valid_stocks_per_date": float(counts[year_mask].mean()),
                "minimum_valid_stocks_per_date": int(counts[year_mask].min()),
                "mean_top100_overlap_raw_vs_cv": float(np.mean(np.asarray(overlaps)[year_mask])),
            }
        report[field] = {
            "complete_120_day_score_rows": int(counts.sum()),
            "dates_with_any_scores": int(np.count_nonzero(counts)),
            "mean_valid_stocks_per_date": float(counts.mean()),
            "minimum_valid_stocks_per_date": int(counts.min()),
            "mean_top100_overlap_raw_vs_cv": float(np.mean(overlaps)),
            "mean_spearman_score_vs_same_day_level": {
                key: float(np.mean(values)) if values else None
                for key, values in correlations.items()
            },
            "annual": annual,
        }

    result = {
        "audit": "R-23 label-free raw and CV formula coverage",
        "labels_read": False,
        "market_dir": str(args.market_dir.resolve()),
        "calendar_days": int(len(calendar)),
        "signal_period": [args.start_date, args.end_date],
        "signal_dates": int(len(signal_dates)),
        "stock_files": len(files),
        "moving_average_windows": list(WINDOWS),
        "zero_volume_rows": zero_volume_rows,
        "route_results": report,
        "limitations": [
            "daily_market CSV lacks explicit suspension flags and PIT turnover fields",
            "score availability does not establish production field availability time",
            "raw versus CV overlap is a feature diagnostic, not a label or performance comparison",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
