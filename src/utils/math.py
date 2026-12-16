"""Numerical utilities for quantitative analysis.

Uses numpy for vectorized operations. No pandas dependency.
"""

import math as _math

import numpy as np


def rolling_mean(data: np.ndarray, window: int) -> np.ndarray:
    """Return rolling mean of 1-D array. First (window-1) entries are NaN."""
    if window <= 0:
        raise ValueError("window must be positive")
    if len(data) < window:
        return np.full(len(data), np.nan)
    conv = np.convolve(data, np.ones(window) / window, mode="valid")
    result = np.full(len(data), np.nan)
    result[window - 1 :] = conv
    return result


def rolling_std(data: np.ndarray, window: int, ddof: int = 1) -> np.ndarray:
    """Return rolling standard deviation."""
    if window <= 0:
        raise ValueError("window must be positive")
    if len(data) < window:
        return np.full(len(data), np.nan)
    result = np.full(len(data), np.nan)
    for i in range(window - 1, len(data)):
        result[i] = float(np.std(data[i - window + 1 : i + 1], ddof=ddof))
    return result


def ewma(data: np.ndarray, half_life: int) -> np.ndarray:
    """Exponentially weighted moving average."""
    if half_life <= 0:
        raise ValueError("half_life must be positive")
    alpha = 1.0 - _math.exp(_math.log(0.5) / half_life)
    result = np.empty_like(data)
    result[0] = data[0]
    for i in range(1, len(data)):
        result[i] = alpha * data[i] + (1 - alpha) * result[i - 1]
    return result


def ewma_covariance(returns: np.ndarray, half_life: int = 60) -> np.ndarray:
    """EWMA covariance matrix. returns shape: (T, N)."""
    T, N = returns.shape
    alpha = 1.0 - _math.exp(_math.log(0.5) / half_life)
    cov = np.zeros((N, N))
    weights = np.array([(1 - alpha) ** (T - 1 - t) for t in range(T)])
    weights *= alpha / weights.sum() if T > 1 else 1.0
    weighted_returns = returns * np.sqrt(weights)[:, np.newaxis]
    cov = weighted_returns.T @ weighted_returns
    return cov


def winsorize(data: np.ndarray, limits: tuple[float, float] = (0.025, 0.975)) -> np.ndarray:
    """Winsorize 1-D array at given quantile limits."""
    lo = float(np.nanquantile(data, limits[0]))
    hi = float(np.nanquantile(data, limits[1]))
    return np.clip(data, lo, hi)


def cross_sectional_zscore(data: np.ndarray) -> np.ndarray:
    """Z-score standardize cross-sectionally (axis=0)."""
    mean = np.nanmean(data, axis=0)
    std = np.nanstd(data, axis=0)
    std[std == 0] = 1.0
    return (data - mean) / std


def rank_data(data: np.ndarray, ascending: bool = True) -> np.ndarray:
    """Return ranks (0 to N-1) of 1-D array. NaN values get rank -1."""
    result = np.full(len(data), -1, dtype=float)
    valid = ~np.isnan(data)
    if not valid.any():
        return result
    order = np.argsort(data[valid])
    if not ascending:
        order = order[::-1]
    ranks = np.empty(valid.sum(), dtype=float)
    ranks[order] = (
        np.arange(valid.sum(), dtype=float) / (valid.sum() - 1) if valid.sum() > 1 else 0.5
    )
    result[valid] = ranks
    return result


def cov_shrinkage_ledoit_wolf(returns: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf shrinkage covariance estimator.

    Args:
        returns: (T, N) matrix of returns.

    Returns:
        Shrunk covariance matrix (N, N).
    """
    T, N = returns.shape
    sample_cov = np.cov(returns, rowvar=False, ddof=1)

    # Shrinkage target: constant-correlation matrix
    vols = np.sqrt(np.diag(sample_cov))
    corr = sample_cov / np.outer(vols, vols)
    mean_corr = (corr.sum() - N) / (N * (N - 1)) if N > 1 else 0.0
    target = mean_corr * np.outer(vols, vols)
    np.fill_diagonal(target, np.diag(sample_cov))

    # Shrinkage intensity (simplified single-factor estimate)
    delta = 1.0 / T  # asymptotically optimal under normality
    delta = min(max(delta, 0.0), 1.0)

    return delta * target + (1 - delta) * sample_cov


def information_coefficient(alpha: np.ndarray, forward_returns: np.ndarray) -> float:
    """Pearson correlation between alpha predictions and realized forward returns."""
    valid = ~np.isnan(alpha) & ~np.isnan(forward_returns)
    if valid.sum() < 3:
        return 0.0
    return float(np.corrcoef(alpha[valid], forward_returns[valid])[0, 1])


def rank_ic(alpha: np.ndarray, forward_returns: np.ndarray) -> float:
    """Spearman rank correlation between alpha and forward returns."""
    valid = ~np.isnan(alpha) & ~np.isnan(forward_returns)
    if valid.sum() < 3:
        return 0.0
    rank_a = rank_data(alpha[valid])
    rank_f = rank_data(forward_returns[valid])
    return float(np.corrcoef(rank_a, rank_f)[0, 1])


def quantile_cut(data: np.ndarray, n_quantiles: int = 5) -> np.ndarray:
    """Assign each element to a quantile group 0..n_quantiles-1. NaN -> -1."""
    result = np.full(len(data), -1, dtype=int)
    valid = ~np.isnan(data)
    if valid.sum() < n_quantiles:
        return result
    qs = np.nanquantile(data[valid], np.linspace(0, 1, n_quantiles + 1))
    qs[0] = -np.inf
    qs[-1] = np.inf
    for i in range(n_quantiles):
        mask = valid & (data >= qs[i]) & (data < qs[i + 1])
        result[mask] = i
    return result
