"""Vectorized built-in factor evaluation over the memory-mapped market panel."""

from __future__ import annotations

import numpy as np

from recall.library import Beta, Illiquidity, Momentum, Reversal, RSI, Turnover, Volatility
from recall.recall_range_momentum import RangeMomentum
from recall.recall_locked_momentum import LockedMomentum
from recall.recall_market_panic_resilience import (
    MarketPanicResilience,
    score_cross_section,
    s3_top_beta_candidates,
)


VECTORIZED_FACTORS = (
    Momentum,
    Reversal,
    Volatility,
    Turnover,
    Illiquidity,
    RSI,
    Beta,
    MarketPanicResilience,
    RangeMomentum,
    LockedMomentum,
)


def compute_factor_matrix(source, factor, benchmark="000300"):
    """Compute one raw factor matrix from a memory-mapped OHLCV panel."""
    panel = source._panel
    total_sessions, total_symbols = panel.shape[:2]
    values = np.full((total_sessions, total_symbols), np.nan, dtype=np.float64)
    if type(factor) in (RangeMomentum, LockedMomentum):
        prices, _ = _price_arrays(panel, source)
        index = {s: j for j, s in enumerate(source.symbols)}
        for i in range(factor.window - 1, total_sessions):
            cols = [index[s] for s in source.get_universe(source.dates[i]) if s != benchmark]
            if not cols:
                continue
            window = slice(i + 1 - factor.window, i + 1)
            fields = (0, 1, 2, 3) if type(factor) is RangeMomentum else (1, 2, 5)
            values[i, cols] = factor.scores(
                *(panel[window, :, k][:, cols] for k in fields), prices[window][:, cols]
            )
    elif type(factor) is Momentum:
        _momentum(
            values,
            panel,
            source,
            factor.days,
            factor.skip_recent,
            1.0,
            calendar_window_days=(factor.days + factor.skip_recent + 5) * 4,
        )
    elif type(factor) is Reversal:
        _momentum(
            values,
            panel,
            source,
            factor.days,
            0,
            -1.0,
            calendar_window_days=factor.days * 2,
        )
    elif type(factor) is Volatility:
        _volatility(values, panel, source, factor.days)
    elif type(factor) is Turnover:
        _turnover(values, panel, source, factor.days)
    elif type(factor) is Illiquidity:
        _illiquidity(values, panel, source, factor.days)
    elif type(factor) is RSI:
        _rsi(values, panel, source, factor.days)
    elif type(factor) is Beta:
        _beta(values, panel, source, factor.days, factor.benchmark)
    elif type(factor) is MarketPanicResilience:
        _market_panic_resilience(values, panel, source, factor, benchmark)
    else:
        raise TypeError(f"Unsupported vectorized factor {type(factor).__name__}")
    return values


def _market_panic_resilience(values, panel, source, factor, benchmark):
    prices, valid = _price_arrays(panel, source)
    returns = np.full(prices.shape, np.nan, dtype=np.float64)
    returns[1:] = np.log(prices[1:] / prices[:-1])
    returns[~valid] = np.nan
    returns[1:][~valid[:-1]] = np.nan
    market_column = source._symbol_index.get(benchmark)
    if market_column is None:
        raise ValueError(f"R-07 requires benchmark data for {benchmark}")
    market_returns = returns[:, market_column]
    symbols = np.asarray(source.symbols, dtype=str)
    score_key = (
        "a_score" if factor.view == "a" else "b_score" if factor.view == "b_nested" else None
    )
    for index, day in enumerate(source.dates):
        eligible_symbols = set(source.get_universe(day))
        eligible = np.fromiter(
            (symbol in eligible_symbols and symbol != benchmark for symbol in symbols),
            dtype=bool,
            count=len(symbols),
        )
        scored = score_cross_section(returns, market_returns, index, eligible)
        values[index] = (
            scored[score_key]
            if score_key is not None
            else s3_top_beta_candidates(scored, symbols.tolist(), limit=100)
        )


def _price_arrays(panel, source):
    close = np.asarray(panel[:, :, 3])
    factor = np.asarray(panel[:, :, 6])
    if getattr(source._source, "_price_adjustment", "raw") == "adjusted":
        adjusted_close = close
    else:
        adjusted_close = close * factor
    valid = np.isfinite(close) & np.isfinite(adjusted_close) & (close > 0)
    return adjusted_close, valid


def _symbol_sessions(valid_column):
    return np.flatnonzero(valid_column)


def _calendar_window_starts(source, sessions, window_days, date_ordinals):
    cutoff_ordinals = date_ordinals[sessions] - window_days
    first_date_indices = np.searchsorted(date_ordinals, cutoff_ordinals, side="left")
    return np.searchsorted(sessions, first_date_indices, side="left")


def _momentum(values, panel, source, days, skip_recent, direction, calendar_window_days=None):
    prices, valid = _price_arrays(panel, source)
    offset = days + skip_recent
    if days <= 0 or skip_recent < 0:
        raise ValueError("Momentum days must be positive and skip_recent non-negative")
    date_ordinals = (
        np.fromiter((day.toordinal() for day in source.dates), dtype=np.int64)
        if calendar_window_days is not None
        else None
    )
    for symbol_index in range(prices.shape[1]):
        sessions = _symbol_sessions(valid[:, symbol_index])
        if len(sessions) <= offset:
            continue
        positions = np.arange(len(sessions))
        eligible = positions >= offset
        if calendar_window_days is not None:
            left = _calendar_window_starts(
                source,
                sessions,
                calendar_window_days,
                date_ordinals,
            )
            eligible &= positions - offset >= left
        positions = positions[eligible]
        if not len(positions):
            continue
        current_sessions = sessions[positions]
        start_positions = positions - offset
        end_positions = positions - skip_recent
        start = prices[sessions[start_positions], symbol_index]
        end = prices[sessions[end_positions], symbol_index]
        returns = end / start - 1.0
        values[current_sessions, symbol_index] = direction * returns


def _volatility(values, panel, source, days):
    prices, valid = _price_arrays(panel, source)
    if days <= 0:
        raise ValueError("Volatility days must be positive")
    minimum_history = max(5, days // 2)
    date_ordinals = np.fromiter((day.toordinal() for day in source.dates), dtype=np.int64)
    window_days = (days + 1) * 2
    for symbol_index in range(prices.shape[1]):
        sessions = _symbol_sessions(valid[:, symbol_index])
        if len(sessions) < minimum_history:
            continue
        series = prices[sessions, symbol_index]
        if len(series) < 4:
            continue
        returns = np.zeros(len(series), dtype=np.float64)
        returns[1:] = series[1:] / series[:-1] - 1.0
        cumulative = np.r_[0.0, np.cumsum(returns)]
        cumulative_square = np.r_[0.0, np.cumsum(returns * returns)]
        positions = np.arange(len(series))
        left = _calendar_window_starts(source, sessions, window_days, date_ordinals)
        history_count = positions - left + 1
        start = np.maximum(left, positions - days)
        count = positions - start
        eligible = (history_count >= minimum_history) & (count >= 3)
        if not eligible.any():
            continue
        selected_positions = positions[eligible]
        selected_start = start[eligible]
        selected_count = count[eligible].astype(np.float64)
        total = cumulative[selected_positions + 1] - cumulative[selected_start + 1]
        total_square = (
            cumulative_square[selected_positions + 1] - cumulative_square[selected_start + 1]
        )
        variance = np.maximum(
            0.0,
            (total_square - total * total / selected_count) / (selected_count - 1),
        )
        values[sessions[selected_positions], symbol_index] = -np.sqrt(variance)


def _turnover(values, panel, source, days):
    if days <= 0:
        raise ValueError("Turnover days must be positive")
    date_ordinals = np.fromiter((day.toordinal() for day in source.dates), dtype=np.int64)
    volume = np.asarray(panel[:, :, 4])
    valid = np.isfinite(volume)
    for symbol_index in range(volume.shape[1]):
        sessions = _symbol_sessions(valid[:, symbol_index])
        series = volume[sessions, symbol_index]
        positive = series > 0
        effective = np.where(positive, series, 0.0)
        cumulative = np.r_[0.0, np.cumsum(effective)]
        cumulative_count = np.r_[0, np.cumsum(positive.astype(np.int64))]
        positions = np.arange(len(sessions))
        left = _calendar_window_starts(source, sessions, days * 2, date_ordinals)
        history_count = positions - left + 1
        start = np.maximum(left, positions - days + 1)
        count = cumulative_count[positions + 1] - cumulative_count[start]
        eligible = (history_count >= 3) & (count > 0)
        if not eligible.any():
            continue
        selected_positions = positions[eligible]
        total = cumulative[selected_positions + 1] - cumulative[start[eligible]]
        selected_count = count[eligible]
        values[sessions[selected_positions], symbol_index] = -(total / selected_count)


def _illiquidity(values, panel, source, days):
    if days <= 0:
        raise ValueError("Illiquidity days must be positive")
    dates = source.dates
    date_ordinals = np.fromiter((day.toordinal() for day in dates), dtype=np.int64)
    prices, valid = _price_arrays(panel, source)
    amount = np.asarray(panel[:, :, 5])
    if getattr(source._source, "_price_adjustment", "raw") == "adjusted":
        adjustment = np.asarray(panel[:, :, 6])
        amount = np.divide(
            amount,
            adjustment,
            out=np.full_like(amount, np.nan),
            where=adjustment > 0,
        )
    for symbol_index in range(prices.shape[1]):
        sessions = _symbol_sessions(valid[:, symbol_index])
        if len(sessions) < 5:
            continue
        series = prices[sessions, symbol_index]
        amounts = amount[sessions, symbol_index]
        returns = np.zeros(len(sessions), dtype=np.float64)
        returns[1:] = np.abs(series[1:] / series[:-1] - 1.0)
        ratios = np.zeros(len(sessions), dtype=np.float64)
        ratio_valid = np.isfinite(amounts) & (amounts > 0)
        ratios[ratio_valid] = returns[ratio_valid] / amounts[ratio_valid] * 1e8
        ratios[~ratio_valid] = 0.0
        ratio_counts = ratio_valid.astype(np.int64)
        ratio_counts[0] = 0
        cumulative = np.r_[0.0, np.cumsum(ratios)]
        cumulative_count = np.r_[0, np.cumsum(ratio_counts)]
        positions = np.arange(len(sessions))
        left = _calendar_window_starts(source, sessions, days * 2, date_ordinals)
        history_count = positions - left + 1
        start = left + 1
        count = cumulative_count[positions + 1] - cumulative_count[start]
        eligible = (history_count >= 5) & (count > 0)
        if not eligible.any():
            continue
        selected_positions = positions[eligible]
        total = cumulative[selected_positions + 1] - cumulative[start[eligible]]
        values[sessions[selected_positions], symbol_index] = total / count[eligible]


def _rsi(values, panel, source, days):
    prices, valid = _price_arrays(panel, source)
    if days <= 0:
        raise ValueError("RSI days must be positive")
    date_ordinals = np.fromiter((day.toordinal() for day in source.dates), dtype=np.int64)
    window_days = days * 3
    for symbol_index in range(prices.shape[1]):
        sessions = _symbol_sessions(valid[:, symbol_index])
        if len(sessions) < days + 1:
            continue
        series = prices[sessions, symbol_index]
        changes = np.diff(series)
        gains = np.maximum(changes, 0.0)
        losses = np.maximum(-changes, 0.0)
        cumulative_gain = np.r_[0.0, np.cumsum(gains)]
        cumulative_loss = np.r_[0.0, np.cumsum(losses)]
        positions = np.arange(days, len(series))
        left = _calendar_window_starts(source, sessions, window_days, date_ordinals)
        eligible = positions - left[positions] >= days
        if not eligible.any():
            continue
        selected_positions = positions[eligible]
        average_gain = (
            cumulative_gain[selected_positions] - cumulative_gain[selected_positions - days]
        ) / days
        average_loss = (
            cumulative_loss[selected_positions] - cumulative_loss[selected_positions - days]
        ) / days
        rsi = np.full(len(selected_positions), 100.0, dtype=np.float64)
        has_losses = average_loss > 0
        relative_strength = average_gain[has_losses] / average_loss[has_losses]
        rsi[has_losses] = 100.0 - 100.0 / (1.0 + relative_strength)
        values[sessions[selected_positions], symbol_index] = -(rsi - 50.0) / 50.0


def _beta(values, panel, source, days, benchmark_symbol):
    """Calculate point-in-time rolling beta using aligned daily close returns."""
    prices, valid = _price_arrays(panel, source)
    if days <= 0:
        raise ValueError("Beta days must be positive")
    symbol_index_by_name = getattr(source, "_symbol_index", None)
    if symbol_index_by_name is None:
        symbol_index_by_name = {symbol: index for index, symbol in enumerate(source.symbols)}
    benchmark_index = symbol_index_by_name.get(benchmark_symbol)
    if benchmark_index is None:
        values[:, :] = 0.0
        return

    total_sessions = len(source.dates)
    date_ordinals = np.fromiter((day.toordinal() for day in source.dates), dtype=np.int64)
    benchmark_sessions = _symbol_sessions(valid[:, benchmark_index])
    benchmark_returns = np.full(total_sessions, np.nan, dtype=np.float64)
    if len(benchmark_sessions) < 2:
        values[:, :] = 0.0
        return
    benchmark_prices = prices[benchmark_sessions, benchmark_index]
    benchmark_returns[benchmark_sessions[1:]] = benchmark_prices[1:] / benchmark_prices[:-1] - 1.0

    window_days = days * 3
    window_starts = (
        np.searchsorted(
            date_ordinals,
            date_ordinals - window_days,
            side="left",
        )
        + 1
    )
    for symbol_index in range(prices.shape[1]):
        values[:, symbol_index] = 0.0
        sessions = _symbol_sessions(valid[:, symbol_index])
        if len(sessions) < 2:
            continue
        stock_prices = prices[sessions, symbol_index]
        stock_returns = stock_prices[1:] / stock_prices[:-1] - 1.0
        return_sessions = sessions[1:]
        market_returns = benchmark_returns[return_sessions]
        common = np.isfinite(market_returns)

        stock_values = np.where(common, stock_returns, 0.0)
        market_values = np.where(common, market_returns, 0.0)
        counts = np.r_[0, np.cumsum(common.astype(np.int64))]
        stock_sums = np.r_[0.0, np.cumsum(stock_values)]
        market_sums = np.r_[0.0, np.cumsum(market_values)]
        stock_market_sums = np.r_[0.0, np.cumsum(stock_values * market_values)]
        market_square_sums = np.r_[0.0, np.cumsum(market_values * market_values)]

        # Convert the session-aligned prefix ranges to each symbol's return indexes.
        start_positions = np.searchsorted(sessions[1:], window_starts, side="left")
        end_positions = np.searchsorted(sessions[1:], np.arange(total_sessions), side="right")
        start_positions = np.minimum(start_positions, end_positions)
        count = counts[end_positions] - counts[start_positions]
        eligible = count >= days
        if not eligible.any():
            continue
        n = count[eligible].astype(np.float64)
        stock_sum = stock_sums[end_positions[eligible]] - stock_sums[start_positions[eligible]]
        market_sum = market_sums[end_positions[eligible]] - market_sums[start_positions[eligible]]
        cross_sum = (
            stock_market_sums[end_positions[eligible]]
            - stock_market_sums[start_positions[eligible]]
        )
        market_square_sum = (
            market_square_sums[end_positions[eligible]]
            - market_square_sums[start_positions[eligible]]
        )
        covariance = cross_sum / n - (stock_sum / n) * (market_sum / n)
        market_variance = market_square_sum / n - (market_sum / n) ** 2
        values[np.flatnonzero(eligible), symbol_index] = np.nan
        valid_variance = market_variance > 0
        output_sessions = np.flatnonzero(eligible)[valid_variance]
        values[output_sessions, symbol_index] = (
            -covariance[valid_variance] / market_variance[valid_variance]
        )
