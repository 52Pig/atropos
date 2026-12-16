"""Single-factor diagnostics, redundancy analysis, and daily-return summaries."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Return stable one-based ranks with average ranks for ties."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    sorted_ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        sorted_ranks[start:end] = (start + 1 + end) / 2.0
        start = end
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = sorted_ranks
    return ranks


def safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 3 or len(left) != len(right):
        return float("nan")
    if np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def ic_series_summary(values: list[float]) -> dict[str, Any]:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if not len(finite):
        return {
            "mean": None,
            "std": None,
            "icir": None,
            "hit_rate": None,
            "observations": 0,
        }
    std = float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0
    mean = float(np.mean(finite))
    return {
        "mean": mean,
        "std": std,
        "icir": mean / std if std > 0 else None,
        "hit_rate": float(np.mean(finite > 0)),
        "observations": int(len(finite)),
    }


def return_summary(daily_returns: list[float]) -> dict[str, Any]:
    values = np.asarray([value for value in daily_returns if math.isfinite(value)], dtype=float)
    if not len(values):
        return {
            "observations": 0,
            "total_return": None,
            "annualized_return": None,
            "annualized_volatility": None,
            "sharpe_ratio": None,
            "max_drawdown": None,
            "win_rate": None,
        }
    if np.any(values < -1):
        raise ValueError("Daily return cannot be below -100%")
    nav = np.cumprod(1.0 + values)
    total_return = float(nav[-1] - 1.0)
    years = len(values) / 252.0
    annualized = float(nav[-1] ** (1.0 / years) - 1.0) if nav[-1] > 0 and years > 0 else -1.0
    volatility = float(np.std(values, ddof=1) * math.sqrt(252.0)) if len(values) > 1 else 0.0
    sharpe = (annualized - 0.02) / volatility if volatility > 0 else None
    peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
    drawdown = nav / peak - 1.0
    return {
        "observations": int(len(values)),
        "total_return": total_return,
        "annualized_return": annualized,
        "annualized_volatility": volatility,
        "sharpe_ratio": sharpe,
        "max_drawdown": float(-np.min(drawdown)),
        "win_rate": float(np.mean(values > 0)),
    }


def forward_return_summary(forward_returns: list[float]) -> dict[str, Any]:
    """Summarize overlapping forward labels without treating them as a portfolio."""
    values = np.asarray([value for value in forward_returns if math.isfinite(value)], dtype=float)
    if not len(values):
        return {
            "observations": 0,
            "mean_forward_return": None,
            "median_forward_return": None,
            "positive_fraction": None,
        }
    return {
        "observations": int(len(values)),
        "mean_forward_return": float(np.mean(values)),
        "median_forward_return": float(np.median(values)),
        "positive_fraction": float(np.mean(values > 0)),
    }


def spread_summary(forward_spreads: list[float]) -> dict[str, Any]:
    """Summarize per-date forward-return spreads without annualizing them."""
    values = np.asarray([value for value in forward_spreads if math.isfinite(value)], dtype=float)
    if not len(values):
        return {
            "observations": 0,
            "mean_forward_spread": None,
            "median_forward_spread": None,
            "positive_fraction": None,
        }
    return {
        "observations": int(len(values)),
        "mean_forward_spread": float(np.mean(values)),
        "median_forward_spread": float(np.median(values)),
        "positive_fraction": float(np.mean(values > 0)),
    }


def analyze_factor_panel(
    panel: dict[str, dict[str, dict[str, float]]],
    forward_returns: dict[int, dict[str, dict[str, float]]],
    factor_names: list[str],
    quantile: float,
    minimum_cross_section: int,
    exact_tolerance: float,
    high_correlation_threshold: float,
) -> dict[str, Any]:
    """Analyze ICs, tails, and cross-sectional redundancy from one cached panel."""
    dates = sorted(panel)
    factor_daily = {name: [] for name in factor_names}
    factor_ic = {name: {horizon: [] for horizon in forward_returns} for name in factor_names}
    factor_rank_ic = {name: {horizon: [] for horizon in forward_returns} for name in factor_names}
    tail_returns = {
        name: {horizon: {"long": [], "bottom": [], "long_short": []} for horizon in forward_returns}
        for name in factor_names
    }

    for day in dates:
        daily_scores = panel[day]
        for factor_name in factor_names:
            scores = daily_scores.get(factor_name, {})
            eligible = {
                symbol: float(value)
                for symbol, value in scores.items()
                if value is not None and math.isfinite(float(value))
            }
            for horizon, returns_by_date in forward_returns.items():
                returns = returns_by_date.get(day, {})
                common = sorted(set(eligible) & set(returns))
                if len(common) < minimum_cross_section:
                    factor_ic[factor_name][horizon].append(float("nan"))
                    factor_rank_ic[factor_name][horizon].append(float("nan"))
                    continue
                score_values = np.asarray([eligible[symbol] for symbol in common], dtype=float)
                return_values = np.asarray([returns[symbol] for symbol in common], dtype=float)
                factor_ic[factor_name][horizon].append(
                    safe_correlation(score_values, return_values)
                )
                factor_rank_ic[factor_name][horizon].append(
                    safe_correlation(average_ranks(score_values), average_ranks(return_values))
                )

                order = np.argsort(score_values, kind="mergesort")
                count = max(1, int(math.floor(len(order) * quantile)))
                low_return = float(np.mean(return_values[order[:count]]))
                high_return = float(np.mean(return_values[order[-count:]]))
                tail_returns[factor_name][horizon]["long"].append(high_return)
                tail_returns[factor_name][horizon]["bottom"].append(low_return)
                tail_returns[factor_name][horizon]["long_short"].append(high_return - low_return)

            factor_daily[factor_name].append(eligible)

    summaries = {}
    daily_rows = []
    for factor_name in factor_names:
        horizons = {}
        for horizon in forward_returns:
            long_values = tail_returns[factor_name][horizon]["long"]
            bottom_values = tail_returns[factor_name][horizon]["bottom"]
            spread_values = tail_returns[factor_name][horizon]["long_short"]
            horizons[str(horizon)] = {
                "ic": ic_series_summary(factor_ic[factor_name][horizon]),
                "rank_ic": ic_series_summary(factor_rank_ic[factor_name][horizon]),
                "long_top": forward_return_summary(long_values),
                "long_bottom": forward_return_summary(bottom_values),
                "short_bottom_directional_diagnostic": spread_summary(
                    [-value for value in bottom_values]
                ),
                "long_short_spread_diagnostic": spread_summary(spread_values),
            }
            if horizon == min(forward_returns):
                for index, day in enumerate(dates):
                    daily_rows.append(
                        {
                            "date": day,
                            "factor": factor_name,
                            "ic": _finite_or_none(factor_ic[factor_name][horizon][index]),
                            "rank_ic": _finite_or_none(factor_rank_ic[factor_name][horizon][index]),
                            "long_top_return": _finite_or_none(long_values[index])
                            if index < len(long_values)
                            else None,
                            "long_bottom_return": _finite_or_none(bottom_values[index])
                            if index < len(bottom_values)
                            else None,
                            "long_short_spread": _finite_or_none(spread_values[index])
                            if index < len(spread_values)
                            else None,
                        }
                    )
        summaries[factor_name] = {"horizons": horizons}

    correlation_rows = factor_correlation_rows(
        factor_daily,
        factor_names,
        quantile,
        exact_tolerance,
        high_correlation_threshold,
        minimum_cross_section,
    )
    return {
        "factor_summary": summaries,
        "factor_correlation": correlation_rows,
        "daily_metrics": daily_rows,
    }


def analyze_factor_matrices(
    dates,
    symbols,
    score_matrices,
    forward_return_matrices,
    factor_names,
    quantile,
    minimum_cross_section,
    exact_tolerance,
    high_correlation_threshold,
):
    """Analyze dense date/symbol panels without materializing large Python maps."""
    factor_summary = {}
    daily_metrics = []
    horizon_summaries = {}

    for factor_name in factor_names:
        horizon_summaries[factor_name] = {}
        for horizon, return_matrix in forward_return_matrices.items():
            ic_values = []
            rank_ic_values = []
            long_returns = []
            bottom_returns = []
            spread_returns = []
            for date_index, day in enumerate(dates):
                scores = score_matrices[factor_name][date_index]
                returns = return_matrix[date_index]
                valid = np.isfinite(scores) & np.isfinite(returns)
                if int(valid.sum()) < minimum_cross_section:
                    ic_values.append(float("nan"))
                    rank_ic_values.append(float("nan"))
                    long_returns.append(float("nan"))
                    bottom_returns.append(float("nan"))
                    spread_returns.append(float("nan"))
                else:
                    score_values = scores[valid]
                    return_values = returns[valid]
                    ic_values.append(safe_correlation(score_values, return_values))
                    rank_ic_values.append(
                        safe_correlation(average_ranks(score_values), average_ranks(return_values))
                    )
                    order = np.argsort(score_values, kind="mergesort")
                    count = max(1, int(math.floor(len(order) * quantile)))
                    bottom = float(np.mean(return_values[order[:count]]))
                    top = float(np.mean(return_values[order[-count:]]))
                    bottom_returns.append(bottom)
                    long_returns.append(top)
                    spread_returns.append(top - bottom)
                if horizon == min(forward_return_matrices):
                    daily_metrics.append(
                        {
                            "date": day.isoformat(),
                            "factor": factor_name,
                            "ic": _finite_or_none(ic_values[-1]),
                            "rank_ic": _finite_or_none(rank_ic_values[-1]),
                            "long_top_return": _finite_or_none(long_returns[-1]),
                            "long_bottom_return": _finite_or_none(bottom_returns[-1]),
                            "short_bottom_directional_return": _finite_or_none(-bottom_returns[-1]),
                            "long_short_spread": _finite_or_none(spread_returns[-1]),
                        }
                    )
            horizon_summaries[factor_name][str(horizon)] = {
                "ic": ic_series_summary(ic_values),
                "rank_ic": ic_series_summary(rank_ic_values),
                "long_top": forward_return_summary(long_returns),
                "long_bottom": forward_return_summary(bottom_returns),
                "short_bottom_directional_diagnostic": spread_summary(
                    [-value for value in bottom_returns]
                ),
                "long_short_spread_diagnostic": spread_summary(spread_returns),
            }
        factor_summary[factor_name] = {"horizons": horizon_summaries[factor_name]}

    correlation_rows = []
    session_count = len(dates)
    for left_index, left_name in enumerate(factor_names):
        for right_name in factor_names[left_index + 1 :]:
            pearson = []
            rank_corr = []
            exact_score_days = 0
            exact_rank_days = 0
            top_jaccard = []
            comparisons = 0
            left_matrix = score_matrices[left_name]
            right_matrix = score_matrices[right_name]
            for date_index in range(session_count):
                left = left_matrix[date_index]
                right = right_matrix[date_index]
                valid = np.isfinite(left) & np.isfinite(right)
                if int(valid.sum()) < minimum_cross_section:
                    continue
                comparisons += 1
                left_values = left[valid]
                right_values = right[valid]
                correlation = safe_correlation(left_values, right_values)
                rank_correlation = safe_correlation(
                    average_ranks(left_values), average_ranks(right_values)
                )
                if math.isfinite(correlation):
                    pearson.append(correlation)
                if math.isfinite(rank_correlation):
                    rank_corr.append(rank_correlation)
                exact_score_days += int(
                    np.allclose(
                        left_values,
                        right_values,
                        atol=exact_tolerance,
                        rtol=0.0,
                    )
                )
                exact_rank_days += int(
                    np.array_equal(average_ranks(left_values), average_ranks(right_values))
                )
                count = max(1, int(math.floor(int(valid.sum()) * quantile)))
                left_top = set(np.argsort(left_values, kind="mergesort")[-count:].tolist())
                right_top = set(np.argsort(right_values, kind="mergesort")[-count:].tolist())
                union = left_top | right_top
                top_jaccard.append(len(left_top & right_top) / len(union) if union else 1.0)

            mean_corr = float(np.mean(pearson)) if pearson else None
            mean_rank_corr = float(np.mean(rank_corr)) if rank_corr else None
            exact_score_ratio = exact_score_days / comparisons if comparisons else None
            exact_rank_ratio = exact_rank_days / comparisons if comparisons else None
            exact_duplicate = bool(
                comparisons and (exact_score_days == comparisons or exact_rank_days == comparisons)
            )
            correlation_rows.append(
                {
                    "factor_a": left_name,
                    "factor_b": right_name,
                    "comparison_days": comparisons,
                    "mean_cross_sectional_correlation": mean_corr,
                    "mean_rank_correlation": mean_rank_corr,
                    "exact_score_match_ratio": exact_score_ratio,
                    "exact_rank_match_ratio": exact_rank_ratio,
                    "mean_top_quantile_jaccard": float(np.mean(top_jaccard))
                    if top_jaccard
                    else None,
                    "exact_duplicate": exact_duplicate,
                    "highly_redundant": bool(
                        not exact_duplicate
                        and mean_rank_corr is not None
                        and abs(mean_rank_corr) >= high_correlation_threshold
                    ),
                    "correlation_direction": (
                        "same"
                        if mean_rank_corr is not None
                        and mean_rank_corr >= high_correlation_threshold
                        else "inverse"
                        if mean_rank_corr is not None
                        and mean_rank_corr <= -high_correlation_threshold
                        else "mixed"
                    ),
                }
            )

    return {
        "factor_summary": factor_summary,
        "factor_correlation": correlation_rows,
        "daily_metrics": daily_metrics,
    }


def factor_correlation_rows(
    factor_daily: dict[str, list[dict[str, float]]],
    factor_names: list[str],
    quantile: float,
    exact_tolerance: float,
    high_threshold: float,
    minimum_cross_section: int,
) -> list[dict[str, Any]]:
    rows = []
    for left_index, left_name in enumerate(factor_names):
        for right_name in factor_names[left_index + 1 :]:
            pearson = []
            rank_corr = []
            exact_score_days = 0
            exact_rank_days = 0
            top_jaccard = []
            eligible_days = 0
            left_days = factor_daily[left_name]
            right_days = factor_daily[right_name]
            for left, right in zip(left_days, right_days):
                common = sorted(set(left) & set(right))
                if len(common) < minimum_cross_section:
                    continue
                eligible_days += 1
                left_values = np.asarray([left[symbol] for symbol in common], dtype=float)
                right_values = np.asarray([right[symbol] for symbol in common], dtype=float)
                correlation = safe_correlation(left_values, right_values)
                rank_correlation = safe_correlation(
                    average_ranks(left_values), average_ranks(right_values)
                )
                if math.isfinite(correlation):
                    pearson.append(correlation)
                if math.isfinite(rank_correlation):
                    rank_corr.append(rank_correlation)
                exact_score_days += int(
                    np.allclose(
                        left_values,
                        right_values,
                        atol=exact_tolerance,
                        rtol=0.0,
                        equal_nan=True,
                    )
                )
                exact_rank_days += int(
                    np.array_equal(average_ranks(left_values), average_ranks(right_values))
                )
                count = max(1, int(math.floor(len(common) * quantile)))
                left_top = set(np.argsort(left_values, kind="mergesort")[-count:].tolist())
                right_top = set(np.argsort(right_values, kind="mergesort")[-count:].tolist())
                union = left_top | right_top
                top_jaccard.append(len(left_top & right_top) / len(union) if union else 1.0)

            mean_corr = float(np.mean(pearson)) if pearson else None
            mean_rank_corr = float(np.mean(rank_corr)) if rank_corr else None
            exact_score_ratio = exact_score_days / eligible_days if eligible_days else None
            exact_rank_ratio = exact_rank_days / eligible_days if eligible_days else None
            exact_duplicate = bool(
                eligible_days
                and (exact_score_days == eligible_days or exact_rank_days == eligible_days)
            )
            rows.append(
                {
                    "factor_a": left_name,
                    "factor_b": right_name,
                    "comparison_days": eligible_days,
                    "mean_cross_sectional_correlation": mean_corr,
                    "mean_rank_correlation": mean_rank_corr,
                    "exact_score_match_ratio": exact_score_ratio,
                    "exact_rank_match_ratio": exact_rank_ratio,
                    "mean_top_quantile_jaccard": float(np.mean(top_jaccard))
                    if top_jaccard
                    else None,
                    "exact_duplicate": exact_duplicate,
                    "highly_redundant": bool(
                        not exact_duplicate
                        and mean_rank_corr is not None
                        and abs(mean_rank_corr) >= high_threshold
                    ),
                    "correlation_direction": (
                        "same"
                        if mean_rank_corr is not None and mean_rank_corr >= high_threshold
                        else "inverse"
                        if mean_rank_corr is not None and mean_rank_corr <= -high_threshold
                        else "mixed"
                    ),
                }
            )
    return rows


def _finite_or_none(value):
    return float(value) if value is not None and math.isfinite(float(value)) else None
