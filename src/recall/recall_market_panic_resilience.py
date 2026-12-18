"""PIT daily market-panic resilience recall route."""

from __future__ import annotations

from datetime import date, timedelta
import math
import warnings

import numpy as np

from .base import Factor

BENCHMARK = "000300"
BETA_WINDOW = 60
BETA_MIN_PAIRS = 40
BETA_VARIANCE_FLOOR = 1e-12
PRESSURE_WINDOW = 120
PRESSURE_MIN_SESSIONS = 60
PRESSURE_MIN_DOWNS_FOR_QUANTILE = 30
PRESSURE_MIN_DOWNS_FOR_STATE = 30
STOCK_WINDOW = 20
STOCK_MIN_RETURNS = 18


def classify_market_state(
    historical_market_returns: np.ndarray, current_market_return: float
) -> tuple[str, float, float, int]:
    history = historical_market_returns[np.isfinite(historical_market_returns)]
    declines = -history[history < 0]
    if (
        len(history) < PRESSURE_MIN_SESSIONS
        or len(declines) < PRESSURE_MIN_DOWNS_FOR_QUANTILE
        or len(declines) < PRESSURE_MIN_DOWNS_FOR_STATE
    ):
        return "market_state_unknown", math.nan, math.nan, len(declines)
    q80 = float(np.quantile(declines, 0.80, method="linear"))
    q95 = float(np.quantile(declines, 0.95, method="linear"))
    if not np.isfinite(q80) or not np.isfinite(q95) or q80 >= q95:
        return "market_state_unknown", q80, q95, len(declines)
    if not np.isfinite(current_market_return):
        return "market_state_unknown", q80, q95, len(declines)
    market_decline = -current_market_return
    if market_decline <= 0:
        state = "S0"
    elif market_decline < q80:
        state = "S1"
    elif market_decline < q95:
        state = "S2"
    else:
        state = "S3"
    return state, q80, q95, len(declines)


def market_pressure_z(current_market_return: float, historical_market_returns: np.ndarray) -> float:
    historical = historical_market_returns[np.isfinite(historical_market_returns)]
    declines = -historical
    if len(declines) < STOCK_MIN_RETURNS or not np.isfinite(current_market_return):
        return math.nan
    median = float(np.median(declines))
    mad = float(np.median(np.abs(declines - median)))
    return (-current_market_return - median) / mad if mad > 0 else math.nan


def _beta_and_adjusted_sd(
    history_returns: np.ndarray, market_history: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(history_returns) & np.isfinite(market_history[:, None])
    counts = valid.sum(axis=0)
    enough = counts >= BETA_MIN_PAIRS
    safe_counts = np.maximum(counts, 1)
    stock_means = np.where(valid, history_returns, 0.0).sum(axis=0) / safe_counts
    market_means = np.where(valid, market_history[:, None], 0.0).sum(axis=0) / safe_counts
    stock_centered = np.where(valid, history_returns - stock_means, 0.0)
    market_centered = np.where(valid, market_history[:, None] - market_means, 0.0)
    denominator = np.square(market_centered).sum(axis=0)
    market_variance = denominator / np.maximum(counts - 1, 1)
    beta = np.divide(
        (stock_centered * market_centered).sum(axis=0),
        denominator,
        out=np.full(history_returns.shape[1], np.nan),
        where=enough & (market_variance > BETA_VARIANCE_FLOOR),
    )
    adjusted_history = history_returns - market_history[:, None] * beta
    adjusted_history[~valid] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        adjusted_sd = np.nanstd(adjusted_history, axis=0, ddof=1)
    adjusted_sd[(counts < BETA_MIN_PAIRS) | ~np.isfinite(adjusted_sd) | (adjusted_sd <= 0)] = np.nan
    return beta, adjusted_sd, counts


def _stock_decline_z(history_returns: np.ndarray, current_returns: np.ndarray) -> np.ndarray:
    counts = np.isfinite(history_returns).sum(axis=0)
    history_declines = -history_returns
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        medians = np.nanmedian(history_declines, axis=0)
        mads = np.nanmedian(np.abs(history_declines - medians), axis=0)
    return np.divide(
        -current_returns - medians,
        mads,
        out=np.full(current_returns.shape, np.nan),
        where=(counts >= STOCK_MIN_RETURNS) & np.isfinite(mads) & (mads > 0),
    )


def score_cross_section(
    returns: np.ndarray,
    market_returns: np.ndarray,
    index: int,
    eligible: np.ndarray,
) -> dict:
    """Score one date using only return rows through ``index``."""
    current_returns = returns[index]
    market_return = float(market_returns[index])
    pressure_start = max(0, index - PRESSURE_WINDOW)
    state, q80, q95, down_count = classify_market_state(
        market_returns[pressure_start:index], market_return
    )
    market_decline = -market_return if np.isfinite(market_return) else math.nan

    beta_start = index - BETA_WINDOW
    if beta_start >= 0:
        beta, adjusted_sd, beta_pairs = _beta_and_adjusted_sd(
            returns[beta_start:index], market_returns[beta_start:index]
        )
    else:
        beta = np.full(returns.shape[1], np.nan)
        adjusted_sd = np.full(returns.shape[1], np.nan)
        beta_pairs = np.zeros(returns.shape[1], dtype=np.int64)
    beta_valid = np.isfinite(current_returns) & np.isfinite(beta)
    beta_adjusted = current_returns - beta * market_return
    beta_adjusted[~beta_valid] = np.nan

    stock_start = max(0, index - STOCK_WINDOW)
    stock_z = _stock_decline_z(returns[stock_start:index], current_returns)
    a_pre_state = beta_valid & eligible & (market_decline > 0) & (beta_adjusted > 0)
    b_pre_state = a_pre_state & (-current_returns > 0) & np.isfinite(stock_z) & (stock_z > 0)
    state_valid = state != "market_state_unknown"
    a_eligible = a_pre_state & state_valid
    b_eligible = b_pre_state & state_valid
    a_score = np.where(a_eligible, beta_adjusted, np.nan)
    b_score = np.where(b_eligible, stock_z, np.nan)
    return {
        "market_state": state,
        "market_decline": market_decline,
        "q80": q80,
        "q95": q95,
        "historical_down_days": down_count,
        "beta": beta,
        "beta_pairs": beta_pairs,
        "beta_adjusted_return": beta_adjusted,
        "beta_adjusted_return_sd": adjusted_sd,
        "stock_decline_z": stock_z,
        "a_pre_state_eligible": a_pre_state,
        "b_pre_state_eligible": b_pre_state,
        "a_eligible": a_eligible,
        "b_eligible": b_eligible,
        "a_score": a_score,
        "b_score": b_score,
    }


def s3_top_beta_candidates(scored: dict, symbols: list[str], limit: int = 100) -> np.ndarray:
    """Return Beta scores for the highest-A-score candidates, only in S3."""
    scores = np.full(len(symbols), np.nan, dtype=np.float64)
    if scored["market_state"] != "S3":
        return scores
    eligible = np.flatnonzero(np.isfinite(scored["a_score"]) & (scored["a_score"] > 0))
    if not len(eligible):
        return scores
    symbols_array = np.asarray(symbols, dtype=str)
    a_order = eligible[np.lexsort((symbols_array[eligible], -scored["a_score"][eligible]))][:limit]
    beta = scored["beta"]
    valid = a_order[np.isfinite(beta[a_order]) & (beta[a_order] > 0)]
    scores[valid] = beta[valid]
    return scores


class MarketPanicResilience(Factor):
    """R-07A main score or R-07B nested re-ranking diagnostic."""

    candidate_quantile = 1.0

    def __init__(self, view: str, name: str):
        super().__init__(name)
        if view not in {"a", "b_nested", "s3_top_beta"}:
            raise ValueError("R-07 view must be 'a', 'b_nested', or 's3_top_beta'")
        self.view = view

    def preprocess(self, values: dict[str, float]) -> dict[str, float]:
        return {
            symbol: float(score)
            for symbol, score in values.items()
            if math.isfinite(float(score)) and float(score) > 0
        }

    def compute(self, universe: list[str], date: date, data_source) -> dict[str, float]:
        session_days = data_source.get_trading_days(date - timedelta(days=300), date)
        if not session_days or session_days[-1] != date or len(session_days) < 122:
            return {symbol: math.nan for symbol in universe}
        session_days = session_days[-122:]
        symbols = list(dict.fromkeys([*universe, BENCHMARK]))
        column_by_symbol = {symbol: column for column, symbol in enumerate(symbols)}
        returns = np.full((len(session_days), len(symbols)), np.nan, dtype=np.float64)
        bars_by_symbol = data_source.get_bars(symbols, session_days[0], session_days[-1])
        for symbol, bars in bars_by_symbol.items():
            column = column_by_symbol[symbol]
            close_by_date = {
                bar.date: bar.adjusted_close()
                for bar in bars
                if math.isfinite(bar.adjusted_close()) and bar.adjusted_close() > 0
            }
            prices = np.asarray(
                [close_by_date.get(day, np.nan) for day in session_days], dtype=np.float64
            )
            returns[1:, column] = np.log(prices[1:] / prices[:-1])
        market_returns = returns[:, column_by_symbol[BENCHMARK]]
        eligible = np.asarray([symbol in universe for symbol in symbols], dtype=bool)
        eligible[column_by_symbol[BENCHMARK]] = False
        scored = score_cross_section(returns, market_returns, len(session_days) - 1, eligible)
        if self.view == "a":
            values = scored["a_score"]
        elif self.view == "b_nested":
            values = scored["b_score"]
        else:
            values = s3_top_beta_candidates(scored, symbols, limit=100)
        return {
            symbol: float(values[column_by_symbol[symbol]])
            for symbol in universe
            if np.isfinite(values[column_by_symbol[symbol]])
        }


def create_factor(params: dict, name: str) -> Factor:
    return MarketPanicResilience(view=params.get("view", "a"), name=name)
