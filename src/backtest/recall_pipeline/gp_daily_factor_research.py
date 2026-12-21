"""Generate and evaluate the frozen R-22 daily factor candidates."""

from __future__ import annotations

import argparse
import csv
import html
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .multi_route_metrics import compute as compute_multi_route_metrics
from .multi_route_metrics import _freeze, _labels
from .incremental_evaluation import block_bootstrap_mean_interval
from recall.combine import round_robin_candidates
from .config import RecallPipelineConfig
from .pipeline import RecallPipelineRunner
from .storage import fingerprint, read_git_provenance, write_json


BASELINE_ROUTES = ("momentum_60_skip_1", "intraday_price_elasticity_ols", "r10_trend_band")
RAW_WINDOWS = {"F006": 12, "F007": 15, "F008": 20, "F009": 4, "F010": 15}
R22_V03_VERSION = "0.3.0"
BENCHMARK_SYMBOLS = {"000300"}
BOOTSTRAP_BLOCK = 20
BOOTSTRAP_ITERATIONS = 2000
BOOTSTRAP_SEED = 20261216
VERSION_ROUTES = {
    "v1_f010_percentile": ("r22_v03_f010_percentile",),
    "v2_f010_raw": ("r22_v03_f010_raw",),
    "v3_f010_price_component": ("r22_v03_f010_price_component",),
    "v4_f010_rank_stability": ("r22_v03_f010_rank_stability",),
    "v5_f008_reverse": ("r22_v03_f008_reverse",),
    "v6_f006_reverse": ("r22_v03_f006_reverse",),
    "v7_f010_plus_f008": ("r22_v03_f010_percentile", "r22_v03_f008_reverse"),
    "v8_f010_plus_f006": ("r22_v03_f010_percentile", "r22_v03_f006_reverse"),
    "v9_f010_f008_f006": (
        "r22_v03_f010_percentile",
        "r22_v03_f008_reverse",
        "r22_v03_f006_reverse",
    ),
}


def _greedy_nearest_match_indices(distances: np.ndarray) -> list[int | None]:
    if distances.ndim != 2:
        raise ValueError("distances must be a two-dimensional matrix")
    available = np.ones(distances.shape[1], dtype=bool)
    matches = []
    for candidate_distances in distances:
        remaining = candidate_distances.copy()
        remaining[~available] = np.inf
        if not np.isfinite(remaining).any():
            matches.append(None)
            continue
        control_index = int(np.argmin(remaining))
        available[control_index] = False
        matches.append(control_index)
    return matches


def _mature_signal_indices(
    calendar: pd.DatetimeIndex, start: date, end: date, horizon: int = 5
) -> list[int]:
    return [
        index
        for index, day in enumerate(calendar)
        if start <= day.date() <= end
        and index + horizon < len(calendar)
        and calendar[index + horizon].date() <= end
    ]


def rolling_covariance(x: np.ndarray, y: np.ndarray, window: int) -> np.ndarray:
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("x and y must be aligned two-dimensional arrays")
    result = np.full(x.shape, np.nan, dtype=np.float64)
    for end in range(window - 1, x.shape[0]):
        x_window = x[end - window + 1 : end + 1]
        y_window = y[end - window + 1 : end + 1]
        valid = np.isfinite(x_window).all(axis=0) & np.isfinite(y_window).all(axis=0)
        if not valid.any():
            continue
        x_valid = x_window[:, valid]
        y_valid = y_window[:, valid]
        x_centered = x_valid - x_valid.mean(axis=0)
        y_centered = y_valid - y_valid.mean(axis=0)
        result[end, valid] = np.sum(x_centered * y_centered, axis=0) / (window - 1)
    return result


def rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    if values.ndim != 2:
        raise ValueError("values must be a two-dimensional array")
    result = np.full(values.shape, np.nan, dtype=np.float64)
    for end in range(window - 1, values.shape[0]):
        block = values[end - window + 1 : end + 1]
        valid = np.isfinite(block).all(axis=0)
        if valid.any():
            result[end, valid] = np.std(block[:, valid], axis=0, ddof=1)
    return result


def cross_sectional_percentile(values: np.ndarray) -> np.ndarray:
    result = np.full(values.shape, np.nan, dtype=np.float64)
    for day_index, row in enumerate(values):
        valid = np.isfinite(row)
        count = int(valid.sum())
        if count:
            result[day_index, valid] = (
                pd.Series(row[valid]).rank(pct=True, method="average").to_numpy()
            )
    return result


def cross_sectional_rank(values: np.ndarray) -> np.ndarray:
    result = np.full(values.shape, np.nan, dtype=np.float64)
    for day_index, row in enumerate(values):
        valid = np.isfinite(row)
        if valid.any():
            result[day_index, valid] = pd.Series(row[valid]).rank(method="average").to_numpy()
    return result


def _load_panel(market_dir: Path) -> tuple[list[str], pd.DatetimeIndex, dict[str, np.ndarray]]:
    calendar_file = market_dir / "000300.csv"
    if not calendar_file.is_file():
        raise FileNotFoundError(f"PIT benchmark calendar is missing: {calendar_file}")
    calendar = pd.DatetimeIndex(
        pd.to_datetime(pd.read_csv(calendar_file, usecols=["date"])["date"], errors="raise")
    ).sort_values()
    if calendar.has_duplicates:
        raise ValueError("daily market calendar has duplicate dates")
    positions = {day.strftime("%Y-%m-%d"): index for index, day in enumerate(calendar)}
    files = sorted(
        path for path in market_dir.glob("*.csv") if path.stem.zfill(6) not in BENCHMARK_SYMBOLS
    )
    symbols = [path.stem.zfill(6) for path in files]
    index = {symbol: position for position, symbol in enumerate(symbols)}
    panel = {
        field: np.full((len(calendar), len(symbols)), np.nan, dtype=np.float64)
        for field in ("open", "high", "low", "close", "volume", "amount", "adj_factor")
    }
    started = time.monotonic()
    for file_number, path in enumerate(files, start=1):
        frame = pd.read_csv(
            path,
            usecols=["date", "open", "high", "low", "close", "volume", "amount", "adj_factor"],
        )
        if frame["date"].duplicated().any():
            raise ValueError(f"duplicate dates in {path.name}")
        rows = np.array([positions[value] for value in frame["date"].astype(str)], dtype=np.int32)
        column = index[path.stem.zfill(6)]
        for field in panel:
            panel[field][rows, column] = pd.to_numeric(frame[field], errors="coerce").to_numpy(
                dtype=np.float64
            )
        if file_number % 1000 == 0 or file_number == len(files):
            print(
                f"loaded {file_number}/{len(files)} stock files in {time.monotonic() - started:.1f}s",
                flush=True,
            )
    return symbols, calendar, panel


def _holm_adjusted(p_values: dict[str, float]) -> dict[str, dict[str, float]]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted = {}
    running = 0.0
    count = len(ordered)
    for position, (name, p_value) in enumerate(ordered):
        running = max(running, min(1.0, (count - position) * p_value))
        adjusted[name] = {"p_one_sided": p_value, "holm_adjusted_p": running}
    return adjusted


def _bootstrap_p_value(values: list[float], seed: int) -> float | None:
    series = np.asarray(values, dtype=np.float64)
    series = series[np.isfinite(series)]
    if len(series) < BOOTSTRAP_BLOCK:
        return None
    block_count = int(np.ceil(len(series) / BOOTSTRAP_BLOCK))
    starts = np.random.default_rng(seed).integers(
        0, len(series) - BOOTSTRAP_BLOCK + 1, size=(BOOTSTRAP_ITERATIONS, block_count)
    )
    indices = (starts[:, :, None] + np.arange(BOOTSTRAP_BLOCK)).reshape(BOOTSTRAP_ITERATIONS, -1)[
        :, : len(series)
    ]
    means = series[indices].mean(axis=1)
    return float((1 + np.count_nonzero(means <= 0)) / (BOOTSTRAP_ITERATIONS + 1))


def _multiple_testing(daily_paths: dict[str, Path]) -> dict:
    endpoints = ("random_excess_hits", "random_excess_recall", "random_f1_advantage")
    p_values = {}
    for version, daily_path in daily_paths.items():
        with daily_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = [
                row
                for row in csv.DictReader(stream)
                if row["combination"] not in ("baseline_only",)
            ]
        expected_combination = "all_routes" if len(VERSION_ROUTES[version]) > 1 else None
        if expected_combination is None:
            expected_combination = f"baseline_plus_{VERSION_ROUTES[version][0]}"
        selected = [row for row in rows if row["combination"] == expected_combination]
        if not selected:
            raise ValueError(f"Missing daily comparison for {version}: {expected_combination}")
        for endpoint in endpoints:
            values = [float(row[endpoint]) for row in selected if row[endpoint] not in (None, "")]
            p_values[f"{version}:{endpoint}"] = _bootstrap_p_value(values, BOOTSTRAP_SEED)
    available = {name: value for name, value in p_values.items() if value is not None}
    return {
        "method": "one-sided 20-session moving-block bootstrap, 2000 replicates, fixed seed 20261216; Holm across all 9 registered versions and 3 primary endpoints",
        "hypotheses": len(p_values),
        "results": _holm_adjusted(available),
        "not_testable": sorted(name for name, value in p_values.items() if value is None),
    }


def _load_fundamental_caps(root: Path, day: str) -> dict[str, float]:
    path = root / f"{day.replace('-', '')}.csv"
    if not path.is_file():
        return {}
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            value = row.get("total_market_cap")
            if value not in (None, ""):
                number = float(value)
                if np.isfinite(number) and number > 0:
                    result[row["symbol"].zfill(6)] = number
    return result


def _matched_control_results(
    run_root: Path,
    dataset_root: Path,
    market_dir: Path,
    fundamentals_root: Path,
    eligible_universe_by_date: dict[str, set[str]],
    versions: dict[str, tuple[str, ...]],
) -> dict:
    dataset_manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    aliases = dataset_manifest.get("symbol_aliases", {})
    symbols, calendar, raw = _load_panel(market_dir)
    factor = raw["adj_factor"]
    close = raw["close"] * factor
    amount = raw["amount"]
    returns = np.full(close.shape, np.nan, dtype=np.float64)
    returns[1:] = close[1:] / close[:-1] - 1.0
    date_positions = {day.strftime("%Y-%m-%d"): index for index, day in enumerate(calendar)}
    next_session = {
        day.strftime("%Y-%m-%d"): calendar[index + 1].strftime("%Y-%m-%d")
        for index, day in enumerate(calendar[:-1])
    }
    frozen, _ = _freeze(
        run_root / "recall",
        tuple(
            dict.fromkeys(
                (*BASELINE_ROUTES, *(route for routes in versions.values() for route in routes))
            )
        ),
        aliases,
    )
    feature_panel = np.full((len(calendar), len(symbols), 4), np.nan, dtype=np.float64)
    for day, eligible_symbols in eligible_universe_by_date.items():
        day_index = date_positions.get(day)
        available_day = next_session.get(day)
        if day_index is None or day_index < 20 or available_day is None:
            continue
        eligible = {aliases.get(symbol, symbol) for symbol in eligible_symbols}
        caps = _load_fundamental_caps(fundamentals_root, available_day)
        valid_positions = []
        for position, raw_symbol in enumerate(symbols):
            symbol = aliases.get(raw_symbol, raw_symbol)
            if symbol not in eligible:
                continue
            cap = caps.get(raw_symbol)
            recent_amount = amount[day_index - 19 : day_index + 1, position]
            recent_returns = returns[day_index - 19 : day_index + 1, position]
            if (
                cap is None
                or not np.isfinite(close[day_index, position])
                or not np.isfinite(recent_amount).all()
                or not np.isfinite(recent_returns).all()
            ):
                continue
            feature_panel[day_index, position] = (
                cap,
                close[day_index, position],
                float(np.median(recent_amount)),
                float(np.std(recent_returns, ddof=1)),
            )
            valid_positions.append(position)
        if valid_positions:
            positions = np.asarray(valid_positions, dtype=np.int32)
            features = feature_panel[day_index, positions]
            for column in range(features.shape[1]):
                feature_panel[day_index, positions, column] = (
                    pd.Series(features[:, column]).rank(pct=True, method="average").to_numpy()
                )
    states = {
        version: {
            "daily_difference": [],
            "candidate_total": 0,
            "matched_total": 0,
            "matched_candidate_hits": 0,
            "matched_control_hits": 0,
            "annual": {},
            "score_quintiles": {
                str(index): {"candidates": 0, "matched": 0} for index in range(1, 6)
            },
        }
        for version in versions
    }
    quality = {"labels": Counter(), "reasons": Counter(), "excluded": {}}
    for day, valid_labels, targets in _labels(dataset_root, frozen, quality):
        day_index = date_positions.get(day)
        if day_index is None or day_index < 20:
            continue
        lists = frozen[day]
        row = feature_panel[day_index]
        available_positions = np.flatnonzero(np.isfinite(row).all(axis=1))
        position_by_symbol = {}
        for position in available_positions:
            symbol = aliases.get(symbols[position], symbols[position])
            position_by_symbol.setdefault(symbol, int(position))
        available_set = set(position_by_symbol) & set(valid_labels)
        for version, routes in versions.items():
            state = states[version]
            base_order = round_robin_candidates(lists, BASELINE_ROUTES, 500)
            base_set = set(base_order)
            route_list = tuple(dict.fromkeys((*BASELINE_ROUTES, *routes)))
            combined_order = round_robin_candidates(lists, route_list, 500)
            new_order = list(
                dict.fromkeys(symbol for symbol in combined_order if symbol not in base_set)
            )
            state["candidate_total"] += len(new_order)
            candidate_set = set(new_order)
            candidates = [symbol for symbol in new_order if symbol in available_set]
            controls = sorted(available_set - base_set - candidate_set)
            year_row = state["annual"].setdefault(
                day[:4],
                {
                    "days": 0,
                    "candidates": 0,
                    "matched": 0,
                    "candidate_hits": 0,
                    "control_hits": 0,
                },
            )
            year_row["days"] += 1
            year_row["candidates"] += len(new_order)
            for rank in range(len(new_order)):
                bucket = min(5, int(rank * 5 / max(1, len(new_order))) + 1)
                state["score_quintiles"][str(bucket)]["candidates"] += 1
            if not candidates or not controls:
                state["daily_difference"].append(0.0)
                continue
            control_names = sorted(controls)
            control_positions = np.asarray(
                [position_by_symbol[name] for name in control_names], dtype=np.int32
            )
            candidate_positions = [
                position_by_symbol[candidate]
                for candidate in new_order
                if candidate in position_by_symbol
            ]
            distances = np.linalg.norm(
                row[np.asarray(candidate_positions, dtype=np.int32), None, :]
                - row[control_positions][None, :, :],
                axis=2,
            )
            match_indices = _greedy_nearest_match_indices(distances)
            day_candidate_hits = 0
            day_control_hits = 0
            day_matched = 0
            candidate_distance_index = 0
            for rank, candidate in enumerate(new_order):
                bucket = min(5, int(rank * 5 / max(1, len(new_order))) + 1)
                if candidate not in position_by_symbol:
                    continue
                match_index = match_indices[candidate_distance_index]
                candidate_distance_index += 1
                if match_index is None:
                    continue
                control = control_names[match_index]
                day_matched += 1
                day_candidate_hits += int(candidate in targets)
                day_control_hits += int(control in targets)
                state["score_quintiles"][str(bucket)]["matched"] += 1
            state["matched_total"] += day_matched
            state["matched_candidate_hits"] += day_candidate_hits
            state["matched_control_hits"] += day_control_hits
            state["daily_difference"].append(float(day_candidate_hits - day_control_hits))
            year_row["matched"] += day_matched
            year_row["candidate_hits"] += day_candidate_hits
            year_row["control_hits"] += day_control_hits
    result = {}
    for version, state in states.items():
        interval = block_bootstrap_mean_interval(
            state["daily_difference"],
            block_length=BOOTSTRAP_BLOCK,
            iterations=BOOTSTRAP_ITERATIONS,
            seed=BOOTSTRAP_SEED,
        )
        coverage = (
            state["matched_total"] / state["candidate_total"] if state["candidate_total"] else None
        )
        annual_coverage = {
            year: row["matched"] / row["candidates"] if row["candidates"] else None
            for year, row in state["annual"].items()
        }
        coverage_passed = (
            coverage is not None
            and coverage >= 0.90
            and all(value is not None and value >= 0.80 for value in annual_coverage.values())
        )
        result[version] = {
            "method": "same-day one-to-one nearest-neighbor, no replacement; total market cap, close, 20-session median amount, 20-session return volatility; all features ranked within the eligible universe",
            "candidate_count": state["candidate_total"],
            "matched_count": state["matched_total"],
            "coverage": coverage,
            "annual_coverage": annual_coverage,
            "candidate_hits_matched": state["matched_candidate_hits"],
            "control_hits_matched": state["matched_control_hits"],
            "mean_daily_hit_advantage": interval["mean"],
            "hit_advantage_ci_95": interval,
            "annual": state["annual"],
            "score_quintiles": state["score_quintiles"],
            "status": "evaluated" if coverage_passed else "not_determined_low_match_coverage",
        }
    return result


def _factor_diagnostics(
    scores: dict[str, tuple[np.ndarray, str]],
    symbols: list[str],
    calendar: pd.DatetimeIndex,
    dataset_root: Path,
    start: date,
    end: date,
) -> dict:
    symbol_positions = {symbol: index for index, symbol in enumerate(symbols)}
    dataset_manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    aliases = dataset_manifest.get("symbol_aliases", {})
    reverse_aliases = {value: key for key, value in aliases.items()}
    labels_by_day: dict[str, list[tuple[int, float]]] = {}
    date_indices = {
        day.strftime("%Y-%m-%d"): position
        for position, day in enumerate(calendar)
        if start <= day.date() <= end
    }
    label_root = dataset_root / "labels"
    for month in sorted({day[:7].replace("-", "") for day in date_indices}):
        label_file = label_root / f"{month}.csv"
        with label_file.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["signal_date"] not in date_indices or row["label_status"] != "valid":
                    continue
                try:
                    forward_return = float(row["forward_return_5d"])
                except (TypeError, ValueError):
                    continue
                code = row["symbol"].zfill(6)
                security_id = (row.get("security_id") or "").zfill(6)
                if code not in symbol_positions:
                    code = reverse_aliases.get(security_id, security_id)
                column = symbol_positions.get(code)
                if column is None:
                    continue
                labels_by_day.setdefault(row["signal_date"], []).append((column, forward_return))
    result = {}
    daily_values = {route: {"ic": [], "rank_ic": [], "observations": 0} for route in scores}
    for day, pairs in labels_by_day.items():
        positions = np.asarray([pair[0] for pair in pairs], dtype=np.int32)
        returns = np.asarray([pair[1] for pair in pairs], dtype=np.float64)
        day_index = date_indices[day]
        for route, (matrix, direction) in scores.items():
            values = matrix[day_index, positions]
            valid = np.isfinite(values) & np.isfinite(returns)
            if valid.sum() < 3:
                continue
            effective_scores = values[valid] if direction == "descending" else -values[valid]
            effective_returns = returns[valid]
            if np.std(effective_scores) == 0 or np.std(effective_returns) == 0:
                continue
            row = daily_values[route]
            row["ic"].append(float(np.corrcoef(effective_scores, effective_returns)[0, 1]))
            score_ranks = pd.Series(effective_scores).rank(method="average").to_numpy()
            return_ranks = pd.Series(effective_returns).rank(method="average").to_numpy()
            row["rank_ic"].append(float(np.corrcoef(score_ranks, return_ranks)[0, 1]))
            row["observations"] += int(valid.sum())
    for route, values in daily_values.items():
        ic = np.asarray(values["ic"], dtype=np.float64)
        rank_ic = np.asarray(values["rank_ic"], dtype=np.float64)
        result[route] = {
            "observations": values["observations"],
            "ic_days": len(ic),
            "rank_ic_days": len(rank_ic),
            "ic": float(ic.mean()) if len(ic) else None,
            "rank_ic": float(rank_ic.mean()) if len(rank_ic) else None,
            "icir": float(ic.mean() / ic.std(ddof=1)) if len(ic) > 1 and ic.std(ddof=1) else None,
            "rank_icir": float(rank_ic.mean() / rank_ic.std(ddof=1))
            if len(rank_ic) > 1 and rank_ic.std(ddof=1)
            else None,
        }
    return result


def build_scores(
    market_dir: Path,
    eligible_universe_by_date: dict[str, set[str]],
) -> tuple[list[str], pd.DatetimeIndex, dict[str, tuple[np.ndarray, str]]]:
    symbols, calendar, raw = _load_panel(market_dir)
    factor = raw.pop("adj_factor")
    adjusted = {
        name: values * factor
        for name, values in raw.items()
        if name in ("open", "high", "low", "close")
    }
    amount = raw["amount"]
    symbol_positions = {symbol: position for position, symbol in enumerate(symbols)}
    universe_mask = np.zeros((len(calendar), len(symbols)), dtype=bool)
    for day_index, day in enumerate(calendar):
        eligible_symbols = eligible_universe_by_date.get(day.strftime("%Y-%m-%d"), set())
        if eligible_symbols:
            positions = [
                symbol_positions[symbol]
                for symbol in eligible_symbols
                if symbol in symbol_positions
            ]
            universe_mask[day_index, positions] = True
    close_rank = cross_sectional_percentile(np.where(universe_mask, adjusted["close"], np.nan))
    amount_rank = cross_sectional_percentile(np.where(universe_mask, amount, np.nan))
    high_rank_pct = cross_sectional_percentile(np.where(universe_mask, adjusted["high"], np.nan))
    high_rank = cross_sectional_rank(np.where(universe_mask, adjusted["high"], np.nan))
    scores: dict[str, tuple[np.ndarray, str]] = {}

    close_change = adjusted["open"] - adjusted["close"]
    f006_cov = rolling_covariance(close_rank, close_change, RAW_WINDOWS["F006"])
    scores["r22_v03_f006_reverse"] = (-np.sqrt(np.abs(f006_cov)), "ascending")

    low_return_2d = np.full(adjusted["low"].shape, np.nan, dtype=np.float64)
    low_return_2d[2:] = adjusted["low"][2:] / adjusted["low"][:-2] - 1
    f008 = np.full(low_return_2d.shape, np.nan, dtype=np.float64)
    for end in range(21, len(calendar)):
        block = low_return_2d[end - 19 : end + 1]
        valid = np.isfinite(block).all(axis=0) & np.isfinite(amount_rank[end])
        f008[end, valid] = amount_rank[end, valid] * np.min(block[:, valid], axis=0)
    scores["r22_v03_f008_reverse"] = (f008, "ascending")

    raw_rank_high_std = rolling_std(high_rank, RAW_WINDOWS["F010"])
    pct_rank_high_std = rolling_std(high_rank_pct, RAW_WINDOWS["F010"])
    previous_high = np.vstack((np.full((1, len(symbols)), np.nan), adjusted["high"][:-1]))
    previous_close = np.vstack((np.full((1, len(symbols)), np.nan), adjusted["close"][:-1]))
    raw_price_term = np.minimum(adjusted["high"], previous_high)
    relative_price_term = np.minimum(
        adjusted["high"] / adjusted["close"], previous_high / previous_close
    )
    scores["r22_v03_f010_percentile"] = (
        relative_price_term - pct_rank_high_std,
        "descending",
    )
    scores["r22_v03_f010_raw"] = (
        raw_price_term - raw_rank_high_std,
        "descending",
    )
    scores["r22_v03_f010_price_component"] = (relative_price_term, "descending")
    scores["r22_v03_f010_rank_stability"] = (-pct_rank_high_std, "descending")
    for matrix, _ in scores.values():
        matrix[~universe_mask] = np.nan
    return symbols, calendar, scores


def _write_holdings(path: Path, day: date, route: str, rows: list[tuple[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "date",
                "symbol",
                "factor",
                "factor_status",
                "factor_version",
                "score",
                "rank",
                "side",
            ],
        )
        writer.writeheader()
        for rank, (symbol, score) in enumerate(rows, start=1):
            writer.writerow(
                {
                    "date": day.isoformat(),
                    "symbol": symbol,
                    "factor": route,
                    "factor_status": "exploratory",
                    "factor_version": R22_V03_VERSION,
                    "score": f"{score:.12g}",
                    "rank": rank,
                    "side": "long",
                }
            )


def _freeze_baseline_candidates(baseline_root: Path, signal_dates: list[date]) -> Path:
    baseline_root = Path(baseline_root).resolve()
    holdings_root = baseline_root / "recall" / "holdings"
    expected_files = {f"{day:%Y%m%d}.csv" for day in signal_dates}
    route_records = {}
    for route in BASELINE_ROUTES:
        route_root = holdings_root / route
        if not route_root.is_dir():
            raise FileNotFoundError(route_root)
        paths = sorted(route_root.glob("*.csv"))
        actual_files = {path.name for path in paths}
        if actual_files != expected_files:
            missing = sorted(expected_files - actual_files)
            unexpected = sorted(actual_files - expected_files)
            raise ValueError(
                f"Incomplete baseline candidates for {route}: "
                f"missing={missing[:5]}, unexpected={unexpected[:5]}"
            )
        file_records = [
            {
                "name": path.name,
                "size": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in paths
        ]
        route_records[route] = {
            "signal_days": len(paths),
            "files_fingerprint": fingerprint(file_records),
        }

    manifest_path = baseline_root / "recall" / "baseline_candidates_manifest.json"
    write_json(
        manifest_path,
        {
            "schema_version": 1,
            "status": "candidate_generation_complete",
            "pipeline_run_id": baseline_root.name,
            "period": [signal_dates[0].isoformat(), signal_dates[-1].isoformat()],
            "baseline_routes": list(BASELINE_ROUTES),
            "route_files": route_records,
            "candidate_backtest_status": "not_used_for_recall_evaluation",
        },
    )
    return manifest_path


def _combination_name(routes: tuple[str, ...]) -> str:
    return "all_routes" if len(routes) > 1 else f"baseline_plus_{routes[0]}"


def _render_index_html(summary: dict) -> str:
    rows = []
    for version, result in summary["versions"].items():
        combined = result["combined"]
        comparison = result["comparison"]
        intervals = comparison["intervals"]
        hit_ci = intervals["random_excess_hits"]
        recall_ci = intervals["random_excess_recall"]
        f1_ci = intervals["random_f1_advantage"]
        matched = result["matched_controls"]
        matched_ci = matched["hit_advantage_ci_95"]
        matched_coverage = "NA" if matched["coverage"] is None else f"{matched['coverage']:.1%}"
        matched_value = (
            f"{matched['mean_daily_hit_advantage']:+.2f} [{matched_ci['lower_95']:+.2f}, {matched_ci['upper_95']:+.2f}]"
            if matched["mean_daily_hit_advantage"] is not None
            else "NA"
        )
        rows.append(
            "<tr>"
            f"<th>{html.escape(version)}</th>"
            f"<td>{combined['mean_candidates']:.1f}</td>"
            f"<td>{combined['mean_precision']:.2%}</td>"
            f"<td>{combined['mean_recall']:.3%}</td>"
            f"<td>{combined['mean_f1']:.3%}</td>"
            f"<td>{comparison['new_hits']:.2f}</td>"
            f"<td>{comparison['unique_precision']:.2%}</td>"
            f"<td>{comparison['random_excess_hits']:+.2f} [{hit_ci['lower_95']:+.2f}, {hit_ci['upper_95']:+.2f}]</td>"
            f"<td>{comparison['random_excess_recall'] * 100:+.3f} [{recall_ci['lower_95'] * 100:+.3f}, {recall_ci['upper_95'] * 100:+.3f}] pp</td>"
            f"<td>{comparison['random_f1_advantage'] * 100:+.3f} [{f1_ci['lower_95'] * 100:+.3f}, {f1_ci['upper_95'] * 100:+.3f}] pp</td>"
            f"<td>{matched_coverage} / {matched_value}</td>"
            f"<td>{html.escape(matched['status'])}</td>"
            f"<td>{html.escape(result['detail_html'])}</td>"
            "</tr>"
        )
    base = next(iter(summary["versions"].values()))["baseline"]
    holm_rows = [
        f"<tr><td>{html.escape(name)}</td><td>{value['p_one_sided']:.5f}</td><td>{value['holm_adjusted_p']:.5f}</td></tr>"
        for name, value in summary["pooled_holm"]["results"].items()
    ]
    diagnostic_rows = [
        f"<tr><th>{html.escape(route)}</th><td>{values['ic']:.4f}</td><td>{values['rank_ic']:.4f}</td><td>{values['icir']:.4f}</td><td>{values['rank_icir']:.4f}</td><td>{values['observations']}</td></tr>"
        for route, values in summary["factor_diagnostics"].items()
        if values["ic"] is not None
    ]
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>R-22 v0.3 确认期评价</title><style>
body{{font:14px/1.5 Arial,'Microsoft YaHei',sans-serif;color:#202a35;margin:24px;background:#fff}}
h1{{font-size:22px;margin:0 0 8px}}h2{{font-size:17px;margin:28px 0 8px}}
p{{max-width:1100px;color:#4f5b67}}.table-wrap{{overflow:auto}}table{{border-collapse:collapse;width:100%;min-width:1150px}}
th,td{{border:1px solid #d9dee4;padding:7px 9px;text-align:right;white-space:nowrap}}
th:first-child,td:first-child{{text-align:left}}thead{{background:#eef2f5}}a{{color:#126a81}}
.notice{{border-left:4px solid #b47d10;padding:10px 14px;background:#fbf7ea}}
</style></head><body>
<h1>R-22 v0.3.0 确认期评价</h1>
<p>{html.escape(summary["period"]["start"])} 至 {html.escape(summary["period"]["end"])}，{summary["effective_days"]} 个有效评价日，基线 {html.escape(" + ".join(BASELINE_ROUTES))}，自然扩容 B=500。候选先冻结，再关联 recall_target v2 标签。</p>
<p class="notice">此报告是 R-22 路线级历史确认结果。PIT 数据契约、供应商修订链、完整股票池和准入门槛状态见 JSON manifest 与研究文档。五日收益字段是重叠标签诊断。</p>
<h2>候选池与等数量随机扩容</h2><div class="table-wrap"><table><thead><tr><th>版本</th><th>合并候选/日</th><th>Precision</th><th>Recall</th><th>F1</th><th>新增命中/日</th><th>新增 Precision</th><th>随机命中优势/日 (95% CI)</th><th>随机 Recall 优势 (95% CI)</th><th>随机 F1 优势 (95% CI)</th><th>匹配覆盖 / 命中差</th><th>匹配状态</th><th>逐版本详情</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<p>三路基线 Precision {base["mean_precision"]:.2%}，Recall {base["mean_recall"]:.3%}，F1 {base["mean_f1"]:.3%}。逐版本子报告含五日收益、年度结果、252 日滚动窗口、固定预算状态和原始逐日指标。</p>
<h2>27 项主要假设 pooled Holm</h2><div class="table-wrap"><table><thead><tr><th>假设</th><th>单侧 p</th><th>Holm 校正 p</th></tr></thead><tbody>{"".join(holm_rows)}</tbody></table></div>
<h2>因子诊断</h2><div class="table-wrap"><table><thead><tr><th>候选分数</th><th>IC</th><th>Rank IC</th><th>ICIR</th><th>Rank ICIR</th><th>股票日</th></tr></thead><tbody>{"".join(diagnostic_rows)}</tbody></table></div>
<p>IC、Rank IC、ICIR 和 Rank ICIR 仅作候选分数诊断，召回准入以随机扩容和匹配对照为主。</p>
</body></html>"""


def run_research(
    market_dir: Path,
    baseline_root: Path,
    dataset_root: Path,
    fundamentals_root: Path,
    output_root: Path,
    start: date,
    end: date,
    eligible_universe_by_date: dict[str, set[str]],
    timeout_seconds: float = 10800,
) -> Path:
    if end < start or timeout_seconds <= 0:
        raise ValueError("date range and timeout must be positive and ordered")
    market_dir, baseline_root, dataset_root, fundamentals_root, output_root = map(
        lambda path: Path(path).resolve(),
        (market_dir, baseline_root, dataset_root, fundamentals_root, output_root),
    )
    dataset_manifest_path = dataset_root / "manifest.json"
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    if dataset_manifest.get("dataset_version") != "v2":
        raise ValueError("R-22 requires the shared v2 evaluation dataset")
    baseline_manifest_path = baseline_root / "recall" / "baseline_candidates_manifest.json"
    if not baseline_manifest_path.is_file():
        baseline_manifest_path = baseline_root / "recall" / "manifest.json"
    if not baseline_manifest_path.is_file():
        raise FileNotFoundError(f"Baseline candidate manifest is missing under {baseline_root}")
    symbols, calendar, scores = build_scores(market_dir, eligible_universe_by_date)
    signal_indices = _mature_signal_indices(calendar, start, end)
    if not signal_indices:
        raise ValueError("no signal dates in the requested interval")
    signal_dates = [calendar[index].strftime("%Y-%m-%d") for index in signal_indices]
    missing_universe = [day for day in signal_dates if day not in eligible_universe_by_date]
    if missing_universe:
        raise ValueError(f"Missing PIT-eligible universe snapshots: {missing_universe[:5]}")
    route_names = tuple(scores)
    config = {
        "strategy": "R-22 v0.3.0 frozen confirmation",
        "versions": VERSION_ROUTES,
        "period": [start.isoformat(), end.isoformat()],
        "last_mature_signal_date": calendar[signal_indices[-1]].date().isoformat(),
        "primary_label_horizon_sessions": 5,
        "warmup": "full available daily history before signal date",
        "candidate_rule": "PIT eligible universe, top 100 per route, deterministic symbol tie break, no fill",
        "baseline_routes": BASELINE_ROUTES,
        "budget": 500,
        "labels_used_for_candidates": False,
        "confirmation_scope": "R-22 route-level historical confirmation; project-wide untouched status is not claimed",
        "pit_limitations": [
            "source field timing is next_trading_day_or_later unless verified by the data contract",
            "provider revision history has not been verified",
            "full PIT listing, delisting, and suspension histories require confirmation",
        ],
    }
    run_id = f"r22_v03_confirmation_{start:%Y%m%d}_{end:%Y%m%d}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{fingerprint(config)[:8]}"
    run_root = output_root / run_id
    recall_root = run_root / "recall"
    if run_root.exists():
        raise FileExistsError(run_root)
    recall_root.mkdir(parents=True)
    baseline_holdings = baseline_root / "recall" / "holdings"
    for route in BASELINE_ROUTES:
        source = baseline_holdings / route
        if not source.is_dir():
            raise FileNotFoundError(source)
        route_target = recall_root / "holdings" / route
        route_target.mkdir(parents=True)
        for index in signal_indices:
            filename = f"{calendar[index]:%Y%m%d}.csv"
            shutil.copy2(source / filename, route_target / filename)
    started = time.monotonic()
    deadline = started + timeout_seconds
    for route, (matrix, direction) in scores.items():
        route_dir = recall_root / "holdings" / route
        route_dir.mkdir(parents=True)
        for index in signal_indices:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"R-22 candidate generation exceeded {timeout_seconds} seconds")
            day = calendar[index].strftime("%Y-%m-%d")
            eligible_symbols = eligible_universe_by_date[day]
            valid = np.asarray(
                [
                    position
                    for position, symbol in enumerate(symbols)
                    if symbol in eligible_symbols and np.isfinite(matrix[index, position])
                ],
                dtype=np.int32,
            )
            values = matrix[index]
            sort_values = values[valid] if direction == "ascending" else -values[valid]
            order = valid[np.lexsort((valid, sort_values))]
            selected = [(symbols[position], float(values[position])) for position in order[:100]]
            _write_holdings(
                route_dir / f"{calendar[index]:%Y%m%d}.csv", calendar[index].date(), route, selected
            )
        print(f"froze {route}: {len(signal_indices)} signal dates", flush=True)

    market_manifest_path = market_dir.parent / "pit_conversion_manifest.json"
    fundamentals_manifest_path = fundamentals_root / "manifest.json"
    if not market_manifest_path.is_file():
        raise FileNotFoundError(market_manifest_path)
    if not fundamentals_manifest_path.is_file():
        raise FileNotFoundError(fundamentals_manifest_path)
    manifest = {
        "schema_version": 2,
        "stage": "stage1",
        "run_id": run_id,
        "status": "complete",
        "configuration": config,
        "config_fingerprint": fingerprint(config),
        "data_fingerprint": fingerprint(
            [
                str(market_manifest_path),
                str(fundamentals_manifest_path),
                str(dataset_manifest_path),
                str(baseline_manifest_path),
            ]
        ),
        "code_fingerprint": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "git_commit": read_git_provenance(Path(__file__).resolve().parents[3]).get("git_commit"),
        "git_worktree_dirty": True,
        "input_files": [
            {
                "path": str(path),
                "size": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in (
                market_manifest_path,
                fundamentals_manifest_path,
                dataset_manifest_path,
                baseline_manifest_path,
            )
        ],
        "eligible_universe_dates": len(signal_dates),
        "eligible_universe_fingerprint": fingerprint(
            {day: sorted(eligible_universe_by_date[day]) for day in signal_dates}
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(recall_root / "manifest.json", manifest)
    write_json(recall_root / "research_definition.json", config)
    write_json(
        recall_root / "factor_catalog.json",
        [
            {"name": route, "version": R22_V03_VERSION, "status": "exploratory", "backtests": {}}
            for route in route_names
        ],
    )

    evaluation_root = run_root / "evaluations"
    evaluation_root.mkdir(parents=True)
    version_results = {}
    daily_paths = {}
    for version, routes in VERSION_ROUTES.items():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"R-22 evaluation exceeded {timeout_seconds} seconds")
        output_path = evaluation_root / f"{version}.csv"
        compute_multi_route_metrics(
            run_root,
            output_path,
            500,
            dataset_root=dataset_root,
            baseline_routes=BASELINE_ROUTES,
            added_routes=routes,
            seed=BOOTSTRAP_SEED,
        )
        report = json.loads(output_path.with_suffix(".json").read_text(encoding="utf-8"))
        combination = _combination_name(routes)
        version_results[version] = {
            "routes": list(routes),
            "baseline": report["summaries"]["baseline_only"],
            "combined": report["summaries"][combination],
            "comparison": report["comparisons"][combination],
            "annual": {
                key: value
                for key, value in report["annual"].items()
                if key.endswith(" / " + combination)
            },
            "detail_csv": output_path.name,
            "detail_json": output_path.with_suffix(".json").name,
            "detail_html": output_path.with_suffix(".html").name,
        }
        daily_paths[version] = output_path
        print(f"evaluated {version}: {report['effective_days']} days", flush=True)

    pooled_holm = _multiple_testing(daily_paths)
    matched_controls = _matched_control_results(
        run_root,
        dataset_root,
        market_dir,
        fundamentals_root,
        eligible_universe_by_date,
        VERSION_ROUTES,
    )
    for version, match_result in matched_controls.items():
        version_results[version]["matched_controls"] = match_result
    summary = {
        "schema_version": 1,
        "run_id": run_id,
        "period": {
            "start": start.isoformat(),
            "end": calendar[signal_indices[-1]].date().isoformat(),
            "requested_end": end.isoformat(),
            "primary_label_horizon_sessions": 5,
        },
        "effective_days": next(iter(version_results.values()))["combined"]["evaluated_days"],
        "dataset_version": dataset_manifest["dataset_version"],
        "baseline_routes": list(BASELINE_ROUTES),
        "cap": 500,
        "route_k": 100,
        "versions": version_results,
        "pooled_holm": pooled_holm,
        "research_limitations": config["pit_limitations"],
        "factor_diagnostics": _factor_diagnostics(
            scores, symbols, calendar, dataset_root, start, calendar[signal_indices[-1]].date()
        ),
        "report_scope": "exploratory route-level confirmation; no production admission decision",
    }
    write_json(evaluation_root / "r22_v03_summary.json", summary)
    (evaluation_root / "r22_v03_confirmation.html").write_text(
        _render_index_html(summary), encoding="utf-8"
    )
    summary_fields = [
        "version",
        "routes",
        "mean_candidates",
        "mean_precision",
        "mean_recall",
        "mean_f1",
        "new_hits",
        "unique_precision",
        "unique_lift",
        "random_excess_hits",
        "hit_lower_95",
        "hit_upper_95",
        "random_excess_recall",
        "recall_lower_95",
        "recall_upper_95",
        "random_f1_advantage",
        "f1_lower_95",
        "f1_upper_95",
        "mean_return_5d",
        "full_days",
        "matched_coverage",
        "matched_daily_hit_advantage",
        "matched_hit_lower_95",
        "matched_hit_upper_95",
    ]
    with (evaluation_root / "r22_v03_summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_fields)
        writer.writeheader()
        for version, result in version_results.items():
            comparison = result["comparison"]
            intervals = comparison["intervals"]
            writer.writerow(
                {
                    "version": version,
                    "routes": "+".join(result["routes"]),
                    "mean_candidates": result["combined"]["mean_candidates"],
                    "mean_precision": result["combined"]["mean_precision"],
                    "mean_recall": result["combined"]["mean_recall"],
                    "mean_f1": result["combined"]["mean_f1"],
                    "new_hits": comparison["new_hits"],
                    "unique_precision": comparison["unique_precision"],
                    "unique_lift": comparison["unique_lift"],
                    "random_excess_hits": comparison["random_excess_hits"],
                    "hit_lower_95": intervals["random_excess_hits"]["lower_95"],
                    "hit_upper_95": intervals["random_excess_hits"]["upper_95"],
                    "random_excess_recall": comparison["random_excess_recall"],
                    "recall_lower_95": intervals["random_excess_recall"]["lower_95"],
                    "recall_upper_95": intervals["random_excess_recall"]["upper_95"],
                    "random_f1_advantage": comparison["random_f1_advantage"],
                    "f1_lower_95": intervals["random_f1_advantage"]["lower_95"],
                    "f1_upper_95": intervals["random_f1_advantage"]["upper_95"],
                    "mean_return_5d": result["combined"]["mean_return_5d"],
                    "full_days": result["combined"]["full_days"],
                    "matched_coverage": result["matched_controls"]["coverage"],
                    "matched_daily_hit_advantage": result["matched_controls"][
                        "mean_daily_hit_advantage"
                    ],
                    "matched_hit_lower_95": result["matched_controls"]["hit_advantage_ci_95"][
                        "lower_95"
                    ],
                    "matched_hit_upper_95": result["matched_controls"]["hit_advantage_ci_95"][
                        "upper_95"
                    ],
                }
            )
    write_json(
        run_root / "run_summary.json",
        {
            "run_id": run_id,
            "status": "complete",
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "evaluation_root": str(evaluation_root),
            "summary_html": str(evaluation_root / "r22_v03_confirmation.html"),
            "candidate_routes": list(route_names),
            "versions": list(VERSION_ROUTES),
            "effective_days": summary["effective_days"],
        },
    )
    return run_root


def _run_baseline_pipeline(config_path: Path, log_path: Path, timeout_seconds: float) -> None:
    source_root = Path(__file__).resolve().parents[2]
    project_root = source_root.parent
    environment = os.environ.copy()
    existing_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(source_root), existing_pythonpath) if value
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "backtest.run_recall",
        "--config",
        str(config_path.resolve()),
    ]
    with log_path.open("w", encoding="utf-8") as log_stream:
        process = subprocess.Popen(
            command,
            cwd=project_root,
            env=environment,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
        )
        try:
            return_code = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.wait()
            raise TimeoutError(
                f"baseline recall pipeline exceeded {timeout_seconds} seconds; log={log_path}"
            ) from exc
    if return_code != 0:
        raise RuntimeError(
            f"baseline recall pipeline failed with exit code {return_code}; log={log_path}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--fundamentals-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--timeout-seconds", type=float, default=10800)
    args = parser.parse_args()
    pipeline_config = RecallPipelineConfig.from_json(args.config)
    if tuple(factor.get("name") for factor in pipeline_config.factors) != BASELINE_ROUTES:
        raise ValueError(f"R-22 v0.3 requires exactly these baseline routes: {BASELINE_ROUTES}")
    baseline_root = args.baseline_root.resolve() if args.baseline_root else None
    if baseline_root is None:
        baseline_log = args.output_root.resolve() / "baseline_pipeline.log"
        print(f"building baseline, log={baseline_log}", flush=True)
        _run_baseline_pipeline(args.config, baseline_log, args.timeout_seconds)
    runner = RecallPipelineRunner(pipeline_config)
    if baseline_root is None:
        runner.run_recall()
        baseline_root = runner.run_root
    source = runner._get_memory_source(runner._build_factors())
    eligible_universe = {day.isoformat(): set(source.get_universe(day)) for day in source.dates}
    signal_dates = [
        day
        for day in runner._signal_dates()
        if pipeline_config.start_date <= day <= pipeline_config.end_date
    ]
    del source, runner
    baseline_manifest_path = _freeze_baseline_candidates(baseline_root, signal_dates)
    print(f"validated baseline candidate manifest: {baseline_manifest_path}", flush=True)
    print(
        run_research(
            Path(pipeline_config.backtest.data_root),
            baseline_root,
            args.dataset_root,
            args.fundamentals_root,
            args.output_root,
            pipeline_config.start_date,
            pipeline_config.end_date,
            eligible_universe,
            args.timeout_seconds,
        )
    )


if __name__ == "__main__":
    main()
