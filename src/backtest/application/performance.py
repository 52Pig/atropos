"""Performance metrics for backtest results.

All functions operate on daily return series and produce standard
hedge-fund-grade statistics.
"""

import math
from typing import Optional

import numpy as np


def annual_return(daily_returns: list[float], trading_days: int = 252) -> float:
    """Annualized return from daily return series."""
    if not daily_returns:
        return 0.0
    cum = 1.0
    for r in daily_returns:
        cum *= 1 + r
    years = len(daily_returns) / trading_days
    if years <= 0:
        return 0.0
    return cum ** (1 / years) - 1


def annual_volatility(daily_returns: list[float], trading_days: int = 252) -> float:
    """Annualized volatility from daily returns."""
    if len(daily_returns) < 2:
        return 0.0
    return float(np.std(daily_returns, ddof=1)) * math.sqrt(trading_days)


def sharpe_ratio(
    daily_returns: list[float],
    risk_free_rate: float = 0.02,
    trading_days: int = 252,
) -> float:
    """Annualized Sharpe ratio."""
    ann_ret = annual_return(daily_returns, trading_days)
    ann_vol = annual_volatility(daily_returns, trading_days)
    if ann_vol <= 0:
        return 0.0
    return (ann_ret - risk_free_rate) / ann_vol


def sortino_ratio(
    daily_returns: list[float],
    risk_free_rate: float = 0.02,
    trading_days: int = 252,
) -> float:
    """Sortino ratio using downside deviation only."""
    if len(daily_returns) < 2:
        return 0.0
    ann_ret = annual_return(daily_returns, trading_days)
    daily_rf = risk_free_rate / trading_days
    downside = [min(r - daily_rf, 0) for r in daily_returns]
    downside_std = float(np.std(downside, ddof=1)) * math.sqrt(trading_days)
    if downside_std <= 0:
        return 0.0
    return (ann_ret - risk_free_rate) / downside_std


def max_drawdown(nav_series: list[float]) -> tuple[float, int, int]:
    """Return (max_drawdown_pct, peak_idx, trough_idx)."""
    if not nav_series:
        return 0.0, 0, 0
    peak = nav_series[0]
    max_dd = 0.0
    peak_idx = 0
    trough_idx = 0
    current_peak_idx = 0

    for i, nav in enumerate(nav_series):
        if nav > peak:
            peak = nav
            current_peak_idx = i
        dd = (peak - nav) / peak if peak > 0 else 0
        if dd > max_dd:
            max_dd = dd
            peak_idx = current_peak_idx
            trough_idx = i

    return max_dd, peak_idx, trough_idx


def calmar_ratio(
    daily_returns: list[float],
    nav_series: list[float],
    trading_days: int = 252,
) -> float:
    """Annual return / max drawdown."""
    ann_ret = annual_return(daily_returns, trading_days)
    max_dd_val, _, _ = max_drawdown(nav_series)
    if max_dd_val <= 0:
        return 0.0
    return ann_ret / max_dd_val


def win_rate(trades: list) -> float:
    """Fraction of trades with positive net PnL."""
    if not trades:
        return 0.0
    wins = sum(1 for t in trades if t.net_pnl > 0)
    return wins / len(trades)


def profit_loss_ratio(trades: list) -> float:
    """Average profit of winning trades / average loss of losing trades."""
    wins = [t.net_pnl for t in trades if t.net_pnl > 0]
    losses = [abs(t.net_pnl) for t in trades if t.net_pnl < 0]
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 1.0
    if avg_loss <= 0.0:
        return 0.0
    return avg_win / avg_loss


def information_ratio(
    daily_returns: list[float],
    benchmark_returns: list[float],
    trading_days: int = 252,
) -> float:
    """Information ratio: mean(excess_return) / std(excess_return), annualized."""
    if len(daily_returns) < 2:
        return 0.0
    min_len = min(len(daily_returns), len(benchmark_returns))
    excess = [daily_returns[i] - benchmark_returns[i] for i in range(min_len)]
    mean_excess = float(np.mean(excess))
    std_excess = float(np.std(excess, ddof=1))
    if std_excess <= 0:
        return 0.0
    return mean_excess / std_excess * math.sqrt(trading_days)


def turnover_rate(trades: list, nav_series: list[float]) -> float:
    """Average turnover rate per period."""
    if not nav_series:
        return 0.0
    if not trades:
        return 0.0
    total_turnover = sum(float(t.trade_value) for t in trades if hasattr(t, "trade_value"))
    avg_nav = float(np.mean(nav_series))
    if avg_nav <= 0:
        return 0.0
    return total_turnover / avg_nav


def summary_statistics(
    daily_returns: list[float],
    nav_series: list[float],
    trades: list,
    benchmark_returns: Optional[list[float]] = None,
    initial_value: Optional[float] = None,
) -> dict:
    """Return a dictionary of all standard performance metrics."""
    max_dd_val, dd_peak, dd_trough = max_drawdown(nav_series)

    # The first recorded NAV may already include the first session's return.
    # Callers should pass the account's initial capital when available.
    base_value = (
        initial_value if initial_value is not None else (nav_series[0] if nav_series else 0.0)
    )
    stats = {
        "total_return": (nav_series[-1] / base_value - 1) if nav_series and base_value > 0 else 0.0,
        "annual_return": annual_return(daily_returns),
        "annual_volatility": annual_volatility(daily_returns),
        "sharpe_ratio": sharpe_ratio(daily_returns),
        "sortino_ratio": sortino_ratio(daily_returns),
        "max_drawdown": max_dd_val,
        "max_drawdown_duration": dd_trough - dd_peak,
        "calmar_ratio": calmar_ratio(daily_returns, nav_series),
        "win_rate": win_rate(trades),
        "profit_loss_ratio": profit_loss_ratio(trades),
        "total_trades": len(trades),
        "trading_days": len(daily_returns),
        "turnover_rate": turnover_rate(trades, nav_series),
    }

    if benchmark_returns:
        stats["information_ratio"] = information_ratio(daily_returns, benchmark_returns)

    return stats
