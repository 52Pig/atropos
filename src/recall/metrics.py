"""Cross-sectional factor evaluation.

Measures how well alpha predictions correlate with forward returns.
Standard tools for evaluating factor performance:
- IC (Information Coefficient): Pearson correlation
- Rank IC: Spearman rank correlation
- ICIR: Information Coefficient / its standard deviation
- Quantile returns: return spread between top and bottom quantiles
"""

import numpy as np

from utils.math import rank_data


def information_coefficient(
    alpha_vector: dict[str, float],
    forward_returns: dict[str, float],
) -> float:
    """Pearson IC between alpha predictions and forward returns."""
    common = set(alpha_vector) & set(forward_returns)
    if len(common) < 3:
        return 0.0

    alphas = np.array([alpha_vector[s] for s in common])
    fwd = np.array([forward_returns[s] for s in common])

    valid = ~np.isnan(alphas) & ~np.isnan(fwd)
    if valid.sum() < 3:
        return 0.0
    return float(np.corrcoef(alphas[valid], fwd[valid])[0, 1])


def rank_ic(
    alpha_vector: dict[str, float],
    forward_returns: dict[str, float],
) -> float:
    """Spearman rank IC between alpha predictions and forward returns."""
    common = set(alpha_vector) & set(forward_returns)
    if len(common) < 3:
        return 0.0

    syms = list(common)
    alphas = np.array([alpha_vector[s] for s in syms])
    fwd = np.array([forward_returns[s] for s in syms])

    valid = ~np.isnan(alphas) & ~np.isnan(fwd)
    if valid.sum() < 3:
        return 0.0
    rank_a = rank_data(alphas[valid])
    rank_f = rank_data(fwd[valid])
    return float(np.corrcoef(rank_a, rank_f)[0, 1])


def ic_ir(ic_series: list[float]) -> float:
    """Information Coefficient IR = mean(IC) / std(IC).

    A higher ICIR indicates more consistent alpha.
    """
    if len(ic_series) < 3:
        return 0.0
    mean_ic = float(np.mean(ic_series))
    std_ic = float(np.std(ic_series, ddof=1))
    if std_ic <= 0:
        return 0.0
    return mean_ic / std_ic


def quantile_returns(
    alpha_vector: dict[str, float],
    forward_returns: dict[str, float],
    n_quantiles: int = 5,
) -> dict[str, float]:
    """Compute forward return for each quantile group.

    Returns:
        dict with keys f"Q{i}" for i in 1..n_quantiles, plus "spread" (Qn - Q1).
    """
    common = set(alpha_vector) & set(forward_returns)
    if len(common) < n_quantiles:
        return {}

    syms = list(common)
    alphas = np.array([alpha_vector[s] for s in syms])
    fwd = np.array([forward_returns[s] for s in syms])

    valid = ~np.isnan(alphas) & ~np.isnan(fwd)
    if valid.sum() < n_quantiles:
        return {}

    alphas_v = alphas[valid]
    fwd_v = fwd[valid]

    # Sort by alpha
    order = np.argsort(alphas_v)
    fwd_sorted = fwd_v[order]

    # Split into quantiles
    n = len(fwd_sorted)
    result = {}
    for i in range(n_quantiles):
        start = int(n * i / n_quantiles)
        end = int(n * (i + 1) / n_quantiles)
        if end > start:
            result[f"Q{i + 1}"] = float(np.mean(fwd_sorted[start:end]))
        else:
            result[f"Q{i + 1}"] = 0.0

    if f"Q{n_quantiles}" in result and "Q1" in result:
        result["spread"] = result[f"Q{n_quantiles}"] - result["Q1"]

    return result


def factor_decay(
    alpha_vector: dict[str, float],
    forward_returns_by_horizon: dict[int, dict[str, float]],
) -> dict[int, float]:
    """Compute IC across multiple forward horizons to measure factor decay.

    Args:
        alpha_vector: current alpha predictions
        forward_returns_by_horizon: {horizon_days: {symbol: return}}

    Returns:
        {horizon_days: IC}
    """
    result = {}
    for horizon, fwd_ret in sorted(forward_returns_by_horizon.items()):
        ic = information_coefficient(alpha_vector, fwd_ret)
        result[horizon] = ic
    return result
