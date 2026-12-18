"""Run the label-free R-07 market-panic daily-data audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import uuid
import warnings
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from recall.recall_market_panic_resilience import (
    PRESSURE_MIN_DOWNS_FOR_QUANTILE,
    PRESSURE_MIN_DOWNS_FOR_STATE,
    PRESSURE_MIN_SESSIONS,
    PRESSURE_WINDOW,
    STOCK_MIN_RETURNS,
    STOCK_WINDOW,
    classify_market_state,
    market_pressure_z,
    score_cross_section,
)

LOGGER = logging.getLogger(__name__)
BENCHMARK = "000300"
MIN_LISTING_SESSIONS = 20
ACTIVITY_MIN_DAYS = 18
CANDIDATE_LIMIT = 100

DAILY_FIELDS = [
    "date",
    "benchmark_return",
    "market_decline",
    "historical_down_days",
    "q80",
    "q95",
    "q95_loo_max_abs_change",
    "q95_loo_max_relative_change",
    "q95_loo_median_abs_change",
    "market_state",
    "market_pressure_z",
    "universe_count",
    "observed_bar_count",
    "input_ohlcv_rows",
    "valid_ohlc_rows",
    "invalid_adjustment_factor_rows",
    "nonpositive_volume_rows",
    "nonpositive_amount_rows",
    "missing_status_count",
    "st_count",
    "listing_age_proxy_filtered_count",
    "zero_volume_rows",
    "missing_bars_within_observed_life",
    "no_current_return_count",
    "valid_return_count",
    "beta_valid_count",
    "beta_invalid_count",
    "a_positive_count",
    "a_pre_state_gate_count",
    "a_top100_count",
    "a_pre_state_gate_top100_count",
    "b_positive_count",
    "b_pre_state_gate_count",
    "b_top100_count",
    "b_pre_state_gate_top100_count",
    "b_subset_violations",
    "a_b_top100_overlap",
    "breadth_down",
    "median_stock_return",
    "crash_share_below_minus_5pct_log_return",
    "broad_market_group",
]

CANDIDATE_FIELDS = [
    "date",
    "route_view",
    "symbol",
    "score",
    "beta_adjusted_return",
    "stock_decline_z",
    "beta",
    "historical_beta_adjusted_return_sd",
    "activity",
    "rank",
]

EXPOSURE_FIELDS = [
    "date",
    "route_view",
    "candidate_count",
    "daily_mean_return_percentile",
    "daily_mean_return_20d_percentile",
    "daily_mean_volatility_20d_percentile",
    "daily_mean_upside_volatility_20d_percentile",
    "daily_mean_beta_percentile",
    "daily_mean_beta_adjusted_volatility_percentile",
    "daily_mean_activity_percentile",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(values, q, method="linear"))


def _q95_leave_one_out(values: np.ndarray) -> tuple[float, float, float]:
    q95 = _quantile(values, 0.95)
    leave_one_out = np.array(
        [_quantile(np.delete(values, index), 0.95) for index in range(len(values))],
        dtype=np.float64,
    )
    changes = np.abs(leave_one_out - q95)
    return (
        float(changes.max()),
        float((changes / abs(q95)).max()) if q95 else math.nan,
        float(np.median(changes)),
    )


def _rank_descending(scores: np.ndarray, symbols: np.ndarray, limit: int) -> np.ndarray:
    eligible = np.flatnonzero(np.isfinite(scores) & (scores > 0))
    if not len(eligible):
        return eligible
    order = np.lexsort((symbols[eligible], -scores[eligible]))
    return eligible[order[:limit]]


def _load_inputs(data_root: Path, status_path: Path, start: date, end: date, check):
    benchmark_path = data_root / f"{BENCHMARK}.csv"
    if not benchmark_path.is_file() or not status_path.is_file():
        raise FileNotFoundError("Daily benchmark or PIT status input is missing")

    benchmark_frame = pd.read_csv(benchmark_path, dtype={"date": str})
    dates = benchmark_frame["date"].tolist()
    if dates != sorted(set(dates)):
        raise ValueError("Benchmark dates must be unique and ascending")
    benchmark_ohlc = benchmark_frame[["open", "high", "low", "close"]].apply(
        pd.to_numeric, errors="coerce"
    )
    benchmark_valid_ohlc = (
        benchmark_ohlc.notna().all(axis=1)
        & (benchmark_ohlc[["open", "high", "low", "close"]] > 0).all(axis=1)
        & (benchmark_ohlc["low"] <= benchmark_ohlc[["open", "close"]].min(axis=1))
        & (benchmark_ohlc["high"] >= benchmark_ohlc[["open", "close"]].max(axis=1))
        & (benchmark_ohlc["low"] <= benchmark_ohlc["high"])
    )
    benchmark_volume = pd.to_numeric(benchmark_frame["volume"], errors="coerce")
    benchmark_amount = pd.to_numeric(benchmark_frame["amount"], errors="coerce")
    benchmark_quality = {
        "calendar_sessions": len(benchmark_frame),
        "valid_ohlc_sessions": int(benchmark_valid_ohlc.sum()),
        "invalid_ohlc_sessions": int((~benchmark_valid_ohlc).sum()),
        "nonpositive_or_missing_volume_sessions": int(
            (benchmark_volume.isna() | (benchmark_volume <= 0)).sum()
        ),
        "nonpositive_or_missing_amount_sessions": int(
            (benchmark_amount.isna() | (benchmark_amount <= 0)).sum()
        ),
    }
    date_index = {value: index for index, value in enumerate(dates)}
    selected_dates = [
        index for index, value in enumerate(dates) if start.isoformat() <= value <= end.isoformat()
    ]
    if not selected_dates:
        raise ValueError("Requested audit period is outside the benchmark calendar")

    stock_files = sorted(path for path in data_root.glob("*.csv") if path != benchmark_path)
    symbols = np.asarray([path.stem for path in stock_files], dtype=str)
    if len(set(symbols.tolist())) != len(symbols):
        raise ValueError("Duplicate security files found")
    symbol_index = {symbol: index for index, symbol in enumerate(symbols.tolist())}
    shape = (len(dates), len(symbols))
    adjusted_close = np.full(shape, np.nan, dtype=np.float64)
    volume = np.full(shape, np.nan, dtype=np.float64)
    amount = np.full(shape, np.nan, dtype=np.float64)
    bar_quality = {
        "input_ohlcv_rows": np.zeros(len(dates), dtype=np.int64),
        "valid_ohlc_rows": np.zeros(len(dates), dtype=np.int64),
        "invalid_adjustment_factor_rows": np.zeros(len(dates), dtype=np.int64),
        "nonpositive_volume_rows": np.zeros(len(dates), dtype=np.int64),
        "nonpositive_amount_rows": np.zeros(len(dates), dtype=np.int64),
    }
    input_hashes = {str(benchmark_path): _sha256(benchmark_path)}

    for number, path in enumerate(stock_files, start=1):
        check()
        frame = pd.read_csv(
            path,
            dtype={"date": str},
            usecols=["date", "open", "high", "low", "close", "volume", "amount", "adj_factor"],
        )
        if frame["date"].duplicated().any():
            raise ValueError(f"Duplicate security dates in {path}")
        rows = frame["date"].map(date_index)
        if rows.isna().any():
            raise ValueError(f"Security dates do not match the benchmark calendar: {path}")
        index = rows.to_numpy(dtype=np.int64)
        column = symbol_index[path.stem]
        close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=np.float64)
        open_price = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=np.float64)
        high = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=np.float64)
        low = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=np.float64)
        factor = pd.to_numeric(frame["adj_factor"], errors="coerce").to_numpy(dtype=np.float64)
        row_volume = pd.to_numeric(frame["volume"], errors="coerce").to_numpy(dtype=np.float64)
        row_amount = pd.to_numeric(frame["amount"], errors="coerce").to_numpy(dtype=np.float64)
        valid_ohlc = (
            np.isfinite(open_price)
            & np.isfinite(high)
            & np.isfinite(low)
            & np.isfinite(close)
            & (open_price > 0)
            & (high > 0)
            & (low > 0)
            & (close > 0)
            & (low <= np.minimum(open_price, close))
            & (high >= np.maximum(open_price, close))
            & (low <= high)
        )
        np.add.at(bar_quality["input_ohlcv_rows"], index, 1)
        np.add.at(bar_quality["valid_ohlc_rows"], index, valid_ohlc.astype(np.int64))
        np.add.at(
            bar_quality["invalid_adjustment_factor_rows"],
            index,
            ((~np.isfinite(factor)) | (factor <= 0)).astype(np.int64),
        )
        np.add.at(
            bar_quality["nonpositive_volume_rows"],
            index,
            ((~np.isfinite(row_volume)) | (row_volume <= 0)).astype(np.int64),
        )
        np.add.at(
            bar_quality["nonpositive_amount_rows"],
            index,
            ((~np.isfinite(row_amount)) | (row_amount <= 0)).astype(np.int64),
        )
        adjusted = close * factor
        adjusted[
            (~np.isfinite(adjusted)) | (adjusted <= 0) | (~np.isfinite(factor)) | (factor <= 0)
        ] = np.nan
        adjusted_close[index, column] = adjusted
        volume[index, column] = row_volume
        amount[index, column] = row_amount
        input_hashes[str(path)] = _sha256(path)
        if number % 1000 == 0:
            LOGGER.info("Loaded daily bars for %d/%d securities", number, len(stock_files))

    benchmark_close = pd.to_numeric(benchmark_frame["close"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    benchmark_return = np.full(len(dates), np.nan, dtype=np.float64)
    benchmark_return[1:] = np.log(benchmark_close[1:] / benchmark_close[:-1])
    benchmark_return[(~np.isfinite(benchmark_return)) | (benchmark_return <= -1)] = np.nan

    returns = np.full(shape, np.nan, dtype=np.float64)
    returns[1:] = np.log(adjusted_close[1:] / adjusted_close[:-1])
    returns[(~np.isfinite(returns)) | (returns <= -1)] = np.nan

    statuses = np.full(shape, -1, dtype=np.int8)
    status_frame = pd.read_csv(status_path, dtype=str)
    check()
    status_dates = status_frame["date"].map(date_index)
    status_symbols = status_frame["symbol"].map(symbol_index)
    if status_dates.isna().any() or status_symbols.isna().any():
        raise ValueError("PIT status rows do not map to the bar calendar and symbols")
    status_rows = status_dates.to_numpy(dtype=np.int64)
    status_columns = status_symbols.to_numpy(dtype=np.int64)
    flags = status_frame["is_st"].str.lower().map({"true": 1, "false": 0})
    if flags.isna().any():
        raise ValueError("PIT status file contains unknown ST values")
    status_values = flags.to_numpy(dtype=np.int8)
    keys = status_rows * len(symbols) + status_columns
    if len(np.unique(keys)) != len(keys):
        raise ValueError("PIT status file contains duplicate symbol/date rows")
    statuses[status_rows, status_columns] = status_values
    for index in range(1, len(dates)):
        missing = statuses[index] < 0
        statuses[index, missing] = statuses[index - 1, missing]

    input_hashes[str(status_path)] = _sha256(status_path)
    return (
        dates,
        symbols,
        adjusted_close,
        volume,
        amount,
        returns,
        benchmark_return,
        statuses,
        selected_dates,
        input_hashes,
        bar_quality,
        benchmark_quality,
    )


def _percentile(values: np.ndarray, selected_values: np.ndarray) -> float:
    valid = np.sort(values[np.isfinite(values)])
    chosen = selected_values[np.isfinite(selected_values)]
    if not len(valid) or not len(chosen):
        return math.nan
    left = np.searchsorted(valid, chosen, side="left")
    right = np.searchsorted(valid, chosen, side="right")
    return float(np.mean((left + right + 1) / (2 * len(valid))))


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _json_clean(value):
    if isinstance(value, dict):
        return {key: _json_clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_clean(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def _event_clusters(daily_rows: list[dict]) -> list[dict]:
    clusters = []
    active = []
    for row in daily_rows:
        pressure = row["market_state"] in {"S2", "S3"}
        if pressure:
            active.append(row)
        elif active:
            clusters.append(active)
            active = []
    if active:
        clusters.append(active)
    return [
        {
            "cluster_id": f"pressure_{index:03d}",
            "start_date": rows[0]["date"],
            "end_date": rows[-1]["date"],
            "pressure_days": len(rows),
            "s2_days": sum(row["market_state"] == "S2" for row in rows),
            "s3_days": sum(row["market_state"] == "S3" for row in rows),
            "a_positive_candidate_days": sum(row["a_positive_count"] > 0 for row in rows),
            "a_positive_candidates": sum(row["a_positive_count"] for row in rows),
            "a_top100_candidates": sum(row["a_top100_count"] for row in rows),
            "b_positive_candidates": sum(row["b_positive_count"] for row in rows),
            "b_top100_candidates": sum(row["b_top100_count"] for row in rows),
        }
        for index, rows in enumerate(clusters, start=1)
    ]


def run_audit(
    data_root: Path,
    status_path: Path,
    conversion_manifest: Path,
    start: date,
    end: date,
    output_root: Path,
    timeout_seconds: float = 1800,
) -> Path:
    data_root, status_path, conversion_manifest = map(
        Path.resolve, (data_root, status_path, conversion_manifest)
    )
    if not conversion_manifest.is_file():
        raise FileNotFoundError(f"Missing PIT conversion manifest: {conversion_manifest}")
    conversion = json.loads(conversion_manifest.read_text(encoding="utf-8"))
    adjustment_method = conversion.get("conversion", {}).get("adjustment_weight", "")
    if "future_actions=false" not in adjustment_method:
        raise ValueError("Prepared panel does not declare a point-in-time adjustment weight")
    if any(part.lower() == "evaluation_datasets" for part in data_root.parts):
        raise ValueError("Evaluation datasets are prohibited inputs to the label-free audit")
    if conversion.get("period", [None, None])[0] > start.isoformat():
        raise ValueError("PIT panel does not contain enough requested warm-up history")
    if conversion.get("period", [None, None])[1] < end.isoformat():
        raise ValueError("PIT panel ends before the requested audit period")

    output_root = Path.resolve(output_root)
    audit_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    destination = output_root / audit_id
    destination.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(destination / "audit.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    LOGGER.info("Starting label-free R-07 audit %s", audit_id)
    LOGGER.info("Daily panel: %s", data_root)
    LOGGER.info("Signal period: %s through %s", start, end)
    deadline = time.monotonic() + timeout_seconds

    def check_timeout():
        if time.monotonic() > deadline:
            raise TimeoutError(f"R-07 audit exceeded {timeout_seconds:g} seconds")

    (
        dates,
        symbols,
        closes,
        volume,
        amount,
        returns,
        market_returns,
        statuses,
        selected_dates,
        input_hashes,
        bar_quality,
        benchmark_quality,
    ) = _load_inputs(data_root, status_path, start, end, check_timeout)

    first_session = np.full(len(symbols), len(dates), dtype=np.int64)
    last_session = np.full(len(symbols), -1, dtype=np.int64)
    for column in range(len(symbols)):
        observed = np.flatnonzero(np.isfinite(closes[:, column]))
        if len(observed):
            first_session[column] = observed[0]
            last_session[column] = observed[-1]

    daily_rows = []
    candidate_rows = []
    exposure_rows = []
    q95_rows = []
    total_subset_violations = 0
    unknown_reason_counts = {
        "insufficient_sessions": 0,
        "insufficient_down_days_for_quantile": 0,
        "insufficient_down_days_for_state": 0,
        "invalid_quantiles": 0,
    }

    for progress, index in enumerate(selected_dates, start=1):
        check_timeout()
        current_date = dates[index]
        market_return = market_returns[index]
        market_decline = -market_return if np.isfinite(market_return) else math.nan
        history_start = max(0, index - PRESSURE_WINDOW)
        pressure_history = market_returns[history_start:index]
        valid_market_history = pressure_history[np.isfinite(pressure_history)]
        historical_downs = -valid_market_history[valid_market_history < 0]
        state, q80, q95, historical_down_count = classify_market_state(
            pressure_history, market_return
        )
        loo_abs = loo_relative = loo_median = math.nan
        if len(valid_market_history) < PRESSURE_MIN_SESSIONS:
            unknown_reason_counts["insufficient_sessions"] += 1
        elif len(historical_downs) < PRESSURE_MIN_DOWNS_FOR_QUANTILE:
            unknown_reason_counts["insufficient_down_days_for_quantile"] += 1
        else:
            loo_abs, loo_relative, loo_median = _q95_leave_one_out(historical_downs)
            q95_rows.append(
                {
                    "date": current_date,
                    "year": current_date[:4],
                    "historical_down_days": historical_down_count,
                    "q80": q80,
                    "q95": q95,
                    "q95_loo_max_abs_change": loo_abs,
                    "q95_loo_max_relative_change": loo_relative,
                    "q95_loo_median_abs_change": loo_median,
                }
            )
            if state == "market_state_unknown" and (
                not np.isfinite(q80) or not np.isfinite(q95) or q80 >= q95
            ):
                unknown_reason_counts["invalid_quantiles"] += 1
            elif historical_down_count < PRESSURE_MIN_DOWNS_FOR_STATE:
                unknown_reason_counts["insufficient_down_days_for_state"] += 1

        current_close = closes[index]
        current_volume = volume[index]
        known_status = statuses[index] >= 0
        listed_long_enough = (index - first_session) >= MIN_LISTING_SESSIONS
        has_bar = np.isfinite(current_close) & (current_close > 0)
        has_volume = np.isfinite(current_volume) & (current_volume > 0)
        eligible = (
            has_bar
            & has_volume
            & known_status
            & (statuses[index] == 0)
            & listed_long_enough
            & (symbols != BENCHMARK)
        )
        current_returns = returns[index]
        valid_return = eligible & np.isfinite(current_returns)
        universe_count = int(eligible.sum())
        scored = score_cross_section(returns, market_returns, index, eligible)
        beta = scored["beta"]
        beta_sd = scored["beta_adjusted_return_sd"]
        beta_adjusted = scored["beta_adjusted_return"]
        stock_z = scored["stock_decline_z"]
        beta_valid = valid_return & np.isfinite(beta)
        a_pre_state_gate = scored["a_pre_state_eligible"]
        b_pre_state_gate = scored["b_pre_state_eligible"]
        a_pool = scored["a_eligible"]
        b_pool = scored["b_eligible"]
        a_scores = scored["a_score"]
        b_scores = scored["b_score"]
        a_pre_state_scores = np.where(a_pre_state_gate, beta_adjusted, np.nan)
        b_pre_state_scores = np.where(b_pre_state_gate, stock_z, np.nan)
        a_top = _rank_descending(a_scores, symbols, CANDIDATE_LIMIT)
        b_top = _rank_descending(b_scores, symbols, CANDIDATE_LIMIT)
        a_pre_state_top = _rank_descending(a_pre_state_scores, symbols, CANDIDATE_LIMIT)
        b_pre_state_top = _rank_descending(b_pre_state_scores, symbols, CANDIDATE_LIMIT)
        subset_violations = int(np.count_nonzero(b_pool & ~a_pool))
        total_subset_violations += subset_violations

        historical_vol = np.full(len(symbols), np.nan)
        upside_vol = np.full(len(symbols), np.nan)
        return20 = np.full(len(symbols), np.nan)
        start_stock = max(0, index - STOCK_WINDOW)
        stock_history = returns[start_stock:index]
        if len(stock_history):
            valid_counts = np.isfinite(stock_history).sum(axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                historical_vol = np.nanstd(stock_history, axis=0, ddof=1)
                upside_vol = np.sqrt(np.nanmean(np.square(np.maximum(stock_history, 0)), axis=0))
            historical_vol[valid_counts < STOCK_MIN_RETURNS] = np.nan
            upside_vol[valid_counts < STOCK_MIN_RETURNS] = np.nan
            if index >= STOCK_WINDOW:
                past_close = closes[index - STOCK_WINDOW]
                valid_endpoints = (
                    np.isfinite(current_close)
                    & np.isfinite(past_close)
                    & (current_close > 0)
                    & (past_close > 0)
                )
                return20[valid_endpoints] = np.log(
                    current_close[valid_endpoints] / past_close[valid_endpoints]
                )
        amount_history = amount[start_stock:index]
        amount_valid = np.isfinite(amount_history) & (amount_history > 0)
        amount_counts = amount_valid.sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            amount_median = np.nanmedian(np.where(amount_valid, amount_history, np.nan), axis=0)
        activity = np.divide(
            amount[index],
            amount_median,
            out=np.full(len(symbols), np.nan),
            where=(amount_counts >= ACTIVITY_MIN_DAYS)
            & np.isfinite(amount_median)
            & (amount_median > 0),
        )

        breadth_returns = current_returns[valid_return]
        breadth_down = float(np.mean(breadth_returns < 0)) if len(breadth_returns) else math.nan
        median_return = float(np.median(breadth_returns)) if len(breadth_returns) else math.nan
        crash_share = float(np.mean(breadth_returns < -0.05)) if len(breadth_returns) else math.nan
        if market_decline > 0 and breadth_down >= 0.5:
            broad_group = "index_down_broad_decline"
        elif market_decline > 0:
            broad_group = "index_down_market_split"
        elif market_decline <= 0 and breadth_down >= 0.5:
            broad_group = "index_up_broad_decline"
        elif np.isfinite(market_decline):
            broad_group = "index_up_market_normal"
        else:
            broad_group = "market_return_missing"

        historical_market = market_returns[max(0, index - STOCK_WINDOW) : index]
        pressure_z = market_pressure_z(market_return, historical_market)

        a_set = set(a_top.tolist())
        b_set = set(b_top.tolist())
        for route, selected in (("R-07A", a_top), ("R-07B_nested", b_top)):
            for rank, column in enumerate(selected, start=1):
                candidate_rows.append(
                    {
                        "date": current_date,
                        "route_view": route,
                        "symbol": symbols[column],
                        "score": float(a_scores[column] if route == "R-07A" else b_scores[column]),
                        "beta_adjusted_return": float(beta_adjusted[column]),
                        "stock_decline_z": float(stock_z[column]),
                        "beta": float(beta[column]),
                        "historical_beta_adjusted_return_sd": float(beta_sd[column]),
                        "activity": float(activity[column]),
                        "rank": rank,
                    }
                )

        for route, selected in (("R-07A", a_top), ("R-07B_nested", b_top)):
            exposure_rows.append(
                {
                    "date": current_date,
                    "route_view": route,
                    "candidate_count": len(selected),
                    "daily_mean_return_percentile": _percentile(
                        current_returns[eligible], current_returns[selected]
                    ),
                    "daily_mean_return_20d_percentile": _percentile(
                        return20[eligible], return20[selected]
                    ),
                    "daily_mean_volatility_20d_percentile": _percentile(
                        historical_vol[eligible], historical_vol[selected]
                    ),
                    "daily_mean_upside_volatility_20d_percentile": _percentile(
                        upside_vol[eligible], upside_vol[selected]
                    ),
                    "daily_mean_beta_percentile": _percentile(beta[eligible], beta[selected]),
                    "daily_mean_beta_adjusted_volatility_percentile": _percentile(
                        beta_sd[eligible], beta_sd[selected]
                    ),
                    "daily_mean_activity_percentile": _percentile(
                        activity[eligible], activity[selected]
                    ),
                }
            )

        row = {
            "date": current_date,
            "benchmark_return": market_return,
            "market_decline": market_decline,
            "historical_down_days": len(historical_downs),
            "q80": q80,
            "q95": q95,
            "q95_loo_max_abs_change": loo_abs,
            "q95_loo_max_relative_change": loo_relative,
            "q95_loo_median_abs_change": loo_median,
            "market_state": state,
            "market_pressure_z": pressure_z,
            "universe_count": universe_count,
            "observed_bar_count": int(has_bar.sum()),
            **{key: int(values[index]) for key, values in bar_quality.items()},
            "missing_status_count": int((~known_status & has_bar).sum()),
            "st_count": int((known_status & (statuses[index] == 1) & has_bar).sum()),
            "listing_age_proxy_filtered_count": int(
                (
                    has_bar
                    & has_volume
                    & known_status
                    & (statuses[index] == 0)
                    & ~listed_long_enough
                    & (symbols != BENCHMARK)
                ).sum()
            ),
            "zero_volume_rows": int(
                (has_bar & np.isfinite(current_volume) & (current_volume <= 0)).sum()
            ),
            "missing_bars_within_observed_life": int(
                (known_status & ~has_bar & (first_session < index) & (last_session >= index)).sum()
            ),
            "no_current_return_count": int((eligible & ~np.isfinite(current_returns)).sum()),
            "valid_return_count": int(valid_return.sum()),
            "beta_valid_count": int(beta_valid.sum()),
            "beta_invalid_count": int((valid_return & ~np.isfinite(beta)).sum()),
            "a_positive_count": int(a_pool.sum()),
            "a_pre_state_gate_count": int(a_pre_state_gate.sum()),
            "a_top100_count": len(a_top),
            "a_pre_state_gate_top100_count": len(a_pre_state_top),
            "b_positive_count": int(b_pool.sum()),
            "b_pre_state_gate_count": int(b_pre_state_gate.sum()),
            "b_top100_count": len(b_top),
            "b_pre_state_gate_top100_count": len(b_pre_state_top),
            "b_subset_violations": subset_violations,
            "a_b_top100_overlap": len(a_set & b_set),
            "breadth_down": breadth_down,
            "median_stock_return": median_return,
            "crash_share_below_minus_5pct_log_return": crash_share,
            "broad_market_group": broad_group,
        }
        daily_rows.append(row)
        if progress % 100 == 0:
            LOGGER.info(
                "Audited %s (%d/%d signal days)", current_date, progress, len(selected_dates)
            )

    clusters = _event_clusters(daily_rows)
    daily_frame = pd.DataFrame(daily_rows)
    yearly_rows = []
    for year, group in daily_frame.groupby(daily_frame.date.str[:4]):
        yearly_rows.append(
            {
                "year": year,
                "signal_days": len(group),
                "state_s0_days": int((group.market_state == "S0").sum()),
                "state_s1_days": int((group.market_state == "S1").sum()),
                "state_s2_days": int((group.market_state == "S2").sum()),
                "state_s3_days": int((group.market_state == "S3").sum()),
                "unknown_state_days": int((group.market_state == "market_state_unknown").sum()),
                "mean_historical_down_days": float(group.historical_down_days.mean()),
                "mean_q95": float(group.q95.mean()),
                "mean_q95_loo_max_relative_change": float(group.q95_loo_max_relative_change.mean()),
                "mean_eligible_universe": float(group.universe_count.mean()),
                "mean_a_positive_candidates": float(group.a_positive_count.mean()),
                "mean_a_top100_candidates": float(group.a_top100_count.mean()),
                "mean_b_positive_candidates": float(group.b_positive_count.mean()),
                "mean_b_top100_candidates": float(group.b_top100_count.mean()),
                "market_down_days": int((group.market_decline > 0).sum()),
            }
        )
    state_threshold_rows = []
    quantiles_valid = (
        daily_frame.q80.notna() & daily_frame.q95.notna() & (daily_frame.q80 < daily_frame.q95)
    )
    market_down = daily_frame.market_decline > 0
    for minimum_down_days in (30, 40, 50, 60):
        retained = quantiles_valid & (daily_frame.historical_down_days >= minimum_down_days)
        retained_down = retained & market_down
        state_threshold_rows.append(
            {
                "minimum_historical_down_days": minimum_down_days,
                "known_state_days": int(retained.sum()),
                "unknown_state_days": int((~retained).sum()),
                "market_down_candidate_days": int(retained_down.sum()),
                "market_down_days_without_state": int((market_down & ~retained).sum()),
                "r07a_top100_slots": int(
                    daily_frame.loc[retained_down, "a_pre_state_gate_top100_count"].sum()
                ),
                "r07b_top100_slots": int(
                    daily_frame.loc[retained_down, "b_pre_state_gate_top100_count"].sum()
                ),
            }
        )
    q95_frame = pd.DataFrame(q95_rows)
    q95_frame["down_day_count_band"] = pd.cut(
        q95_frame.historical_down_days,
        bins=[0, 39, 49, 59, 200],
        labels=["30-39", "40-49", "50-59", "60+"],
    )
    q95_band_rows = [
        {
            "down_day_count_band": str(band),
            "windows": len(group),
            "mean_q95": float(group.q95.mean()),
            "median_q95": float(group.q95.median()),
            "mean_loo_max_abs_change": float(group.q95_loo_max_abs_change.mean()),
            "median_loo_max_abs_change": float(group.q95_loo_max_abs_change.median()),
            "mean_loo_max_relative_change": float(group.q95_loo_max_relative_change.mean()),
            "median_loo_max_relative_change": float(group.q95_loo_max_relative_change.median()),
        }
        for band, group in q95_frame.groupby("down_day_count_band", observed=True)
    ]
    q95_count_values = q95_frame.historical_down_days.to_numpy(dtype=np.float64)
    q95_stability_values = q95_frame.q95_loo_max_relative_change.to_numpy(dtype=np.float64)
    q95_distribution = {
        "windows": len(q95_frame),
        "minimum_historical_down_days": int(q95_count_values.min())
        if len(q95_count_values)
        else None,
        "p10_historical_down_days": float(np.quantile(q95_count_values, 0.10))
        if len(q95_count_values)
        else None,
        "median_historical_down_days": float(np.median(q95_count_values))
        if len(q95_count_values)
        else None,
        "p90_historical_down_days": float(np.quantile(q95_count_values, 0.90))
        if len(q95_count_values)
        else None,
        "maximum_historical_down_days": int(q95_count_values.max())
        if len(q95_count_values)
        else None,
        "down_day_count_band_windows": {
            band: int(((q95_count_values >= lower) & (q95_count_values <= upper)).sum())
            for band, lower, upper in (
                ("30-39", 30, 39),
                ("40-49", 40, 49),
                ("50-59", 50, 59),
                ("60+", 60, 10000),
            )
        },
        "q95_leave_one_out_max_relative_change": {
            "median": float(np.nanmedian(q95_stability_values))
            if len(q95_stability_values)
            else None,
            "p90": float(np.nanquantile(q95_stability_values, 0.90))
            if len(q95_stability_values)
            else None,
            "maximum": float(np.nanmax(q95_stability_values))
            if len(q95_stability_values)
            else None,
        },
    }
    exposure_frame = pd.DataFrame(exposure_rows)
    exposure_summary = []
    for route, group in exposure_frame.groupby("route_view"):
        values = {field: float(group[field].mean()) for field in EXPOSURE_FIELDS[3:]}
        exposure_summary.append(
            {
                "route_view": route,
                "days_with_candidates": int((group.candidate_count > 0).sum()),
                "mean_daily_candidate_count": float(group.candidate_count.mean()),
                **values,
            }
        )

    panel_quality = {
        field: int(daily_frame[field].sum())
        for field in (
            "input_ohlcv_rows",
            "valid_ohlc_rows",
            "invalid_adjustment_factor_rows",
            "nonpositive_volume_rows",
            "nonpositive_amount_rows",
            "missing_status_count",
            "st_count",
            "listing_age_proxy_filtered_count",
            "zero_volume_rows",
            "missing_bars_within_observed_life",
            "no_current_return_count",
            "beta_invalid_count",
        )
    }

    _write_csv(destination / "market_and_signal_daily.csv", DAILY_FIELDS, daily_rows)
    _write_csv(destination / "candidates_top100.csv", CANDIDATE_FIELDS, candidate_rows)
    _write_csv(destination / "candidate_exposures_daily.csv", EXPOSURE_FIELDS, exposure_rows)
    _write_csv(destination / "yearly_coverage.csv", list(yearly_rows[0]), yearly_rows)
    _write_csv(
        destination / "q95_stability_by_down_days.csv",
        list(q95_band_rows[0]) if q95_band_rows else [],
        q95_band_rows,
    )
    _write_csv(
        destination / "q95_stability_daily.csv",
        [
            "date",
            "year",
            "historical_down_days",
            "q80",
            "q95",
            "q95_loo_max_abs_change",
            "q95_loo_max_relative_change",
            "q95_loo_median_abs_change",
        ],
        q95_rows,
    )
    _write_csv(
        destination / "q95_threshold_coverage.csv",
        list(state_threshold_rows[0]) if state_threshold_rows else [],
        state_threshold_rows,
    )
    _write_csv(
        destination / "pressure_event_clusters.csv",
        list(clusters[0])
        if clusters
        else ["cluster_id", "start_date", "end_date", "pressure_days"],
        clusters,
    )

    conversion_hash = _sha256(conversion_manifest)
    input_hashes[str(conversion_manifest)] = conversion_hash
    hash_payload = "\n".join(f"{path}:{digest}" for path, digest in sorted(input_hashes.items()))
    summary = {
        "audit_id": audit_id,
        "status": "complete_label_free_audit",
        "signal_period": {"start": start.isoformat(), "end": end.isoformat()},
        "warmup_period": {"start": dates[0], "end": dates[selected_dates[0] - 1]},
        "signal_days": len(selected_dates),
        "benchmark_days_in_panel": len(dates),
        "benchmark_ohlcv_quality": benchmark_quality,
        "security_files": len(symbols),
        "candidate_rows": len(candidate_rows),
        "q95_minimum_down_days_for_quantile": PRESSURE_MIN_DOWNS_FOR_QUANTILE,
        "q95_minimum_down_days_for_market_state": PRESSURE_MIN_DOWNS_FOR_STATE,
        "a_b_raw_subset_violations": total_subset_violations,
        "state_days": {
            str(key): int(value)
            for key, value in daily_frame.market_state.value_counts(dropna=False).items()
        },
        "unknown_state_reasons": unknown_reason_counts,
        "q95_stability_by_down_day_count": q95_band_rows,
        "q95_down_day_count_distribution": q95_distribution,
        "q95_threshold_coverage_sensitivity": state_threshold_rows,
        "prepared_panel_quality_totals": panel_quality,
        "pressure_event_clusters": clusters,
        "candidate_exposure_summary": exposure_summary,
        "input_provenance": {
            "daily_panel": str(data_root),
            "status_file": str(status_path),
            "conversion_manifest": str(conversion_manifest),
            "conversion_period": conversion.get("period"),
            "adjustment_method": conversion.get("conversion", {}).get("adjustment_weight"),
            "benchmark_source": conversion.get("conversion", {}).get("benchmark"),
            "provider_revision_history": "not verified by source manifest",
            "future_labels_read": False,
            "evaluation_dataset_accessed": False,
            "input_files_sha256": input_hashes,
            "input_fingerprint_sha256": hashlib.sha256(hash_payload.encode("utf-8")).hexdigest(),
        },
        "unavailable_diagnostics": {
            "listing_date": "the prepared panel's first observed bar is used only as a listing-age proxy; official PIT listing dates were not independently available in the prepared inputs",
            "suspension_reason": "missing bars within a security's observed life are counted but cannot be distinguished from source gaps without a PIT suspension table",
            "float_market_value": "not present in the prepared OHLCV panel; excluded rather than read from next-session-available source fields",
            "historical_sector": "not present in the prepared OHLCV panel; reference fields are withheld as non-PIT",
            "daily_limit_up_status": "not present in the prepared OHLCV panel; no future or current reference fallback used",
        },
        "interpretation": [
            "Q95 leave-one-down-day-out values are descriptive stability diagnostics. No sufficiency threshold was pre-registered, so this audit does not declare a numeric Q95 pass/fail.",
            "Pressure event clusters are consecutive S2/S3 sessions separated by at least one non-S2/S3 session. This label-free stage reports candidate contributions only.",
            "R-07B is tested as a strict subset of the positive R-07A score pool. The two separately truncated Top100 views may have low overlap because their ranking scores differ.",
            "The 2021-2025 signal period is a bounded audit choice matching the project's prepared market panel. It is not an out-of-sample performance period.",
        ],
    }
    (destination / "audit_summary.json").write_text(
        json.dumps(
            _json_clean(summary), ensure_ascii=False, indent=2, allow_nan=False, default=str
        ),
        encoding="utf-8",
    )
    html_rows = "".join(
        f"<tr><th>{key}</th><td>{value}</td></tr>" for key, value in summary["state_days"].items()
    )
    report = (
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>R-07 无标签日线审计</title>"
        "<style>body{font:14px/1.6 'Segoe UI','Microsoft YaHei',sans-serif;max-width:1100px;margin:32px auto;padding:0 20px;color:#18242d}"
        "table{border-collapse:collapse;width:100%}th,td{padding:8px;border-bottom:1px solid #d8e0e5;text-align:left}code{background:#f1f4f5;padding:2px 4px}</style>"
        f"<h1>R-07 无标签日线审计</h1><p>运行 {audit_id}，日期 {start} 至 {end}，共 {len(selected_dates)} 个信号日。</p>"
        "<p>未读取未来标签或评价数据集。2021—2025 是审计窗口，不代表样本外绩效验证。</p>"
        "<h2>市场状态日数</h2><table>" + html_rows + "</table>"
        f"<h2>Q95 留一敏感性分层</h2><p>详见 <code>q95_stability_by_down_days.csv</code>。无预登记阈值，未作数值通过判定。</p>"
        f"<p>当前状态最低下跌日数门槛为 {PRESSURE_MIN_DOWNS_FOR_STATE}。门槛敏感性见 <code>q95_threshold_coverage.csv</code>。</p>"
        f"<h2>候选覆盖</h2><p>R-07A/R-07B 原始候选严格子集违例数：{total_subset_violations}。每日明细见 <code>market_and_signal_daily.csv</code>，Top100 名单见 <code>candidates_top100.csv</code>。</p>"
        "<h2>限制</h2><p>供应商历史回填未获独立验证。流通市值、历史行业和涨停状态不在本次准备的 OHLCV 面板中，未以非 PIT 字段补齐。</p>"
        "<h2>输出</h2><ul><li>market_and_signal_daily.csv</li><li>yearly_coverage.csv</li><li>q95_stability_daily.csv</li><li>q95_stability_by_down_days.csv</li><li>pressure_event_clusters.csv</li><li>candidate_exposures_daily.csv</li><li>candidates_top100.csv</li><li>audit_summary.json</li></ul></html>"
    )
    (destination / "report.html").write_text(report, encoding="utf-8")
    LOGGER.info("Completed label-free R-07 audit at %s", destination)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--status-path", type=Path, required=True)
    parser.add_argument("--conversion-manifest", type=Path, required=True)
    parser.add_argument("--start-date", type=date.fromisoformat, default=date(2021, 1, 1))
    parser.add_argument("--end-date", type=date.fromisoformat, default=date(2025, 12, 31))
    parser.add_argument("--timeout-seconds", type=float, default=1800)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("output/recall_pipeline/market_panic_resilience/audits"),
    )
    args = parser.parse_args()
    path = run_audit(
        args.data_root,
        args.status_path,
        args.conversion_manifest,
        args.start_date,
        args.end_date,
        args.output_root,
        args.timeout_seconds,
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
