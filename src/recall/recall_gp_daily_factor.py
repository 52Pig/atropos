"""Published R-22 daily genetic-programming factor recall routes."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .base import Factor


F010_WINDOW = 15
F008_WINDOW = 20


class GPDailyFactor(Factor):
    """Compute one frozen R-22 route from daily OHLCV bars."""

    def __init__(self, variant: str, name: str, benchmark: str = "000300"):
        super().__init__(name)
        if variant not in {"F010", "F008"}:
            raise ValueError("R-22 factor variant must be F010 or F008")
        self.variant = variant
        self.benchmark = benchmark

    def compute(self, universe: list[str], date: date, data_source) -> dict[str, float]:
        lookback = 16 if self.variant == "F010" else 24
        calendar = data_source.get_trading_days(date - timedelta(days=lookback * 3), date)
        if not calendar or calendar[-1] != date:
            raise ValueError(f"R-22 requires a trading-day calendar ending on {date}")
        required_sessions = F010_WINDOW + 1 if self.variant == "F010" else F008_WINDOW + 2
        if len(calendar) < required_sessions:
            return {}

        sessions = calendar[-required_sessions:]
        historical_universes = {
            session: set(data_source.get_universe(session)) - {self.benchmark}
            for session in sessions
        }
        symbols = sorted(set(universe).union(*historical_universes.values()))
        bars_by_symbol = data_source.get_bars(symbols, sessions[0], date)
        bars_by_day = {
            session: {
                symbol: bar
                for symbol, bars in bars_by_symbol.items()
                for bar in bars
                if bar.date == session
            }
            for session in sessions
        }

        if self.variant == "F010":
            return self._f010(universe, sessions, historical_universes, bars_by_day)
        return self._f008(universe, sessions, historical_universes[date], bars_by_day)

    @staticmethod
    def _adjusted(bar, field: str) -> float:
        value = float(getattr(bar, field))
        if bar.price_mode == "adjusted":
            return value
        return value * float(bar.adj_factor)

    def _f010(self, universe, sessions, historical_universes, bars_by_day):
        rank_history: dict[str, list[float]] = {symbol: [] for symbol in universe}
        for session in sessions[1:]:
            eligible = historical_universes[session]
            highs = {
                symbol: self._adjusted(bar, "high")
                for symbol, bar in bars_by_day[session].items()
                if symbol in eligible and np.isfinite(self._adjusted(bar, "high"))
            }
            ranks = _percentile_ranks(highs)
            for symbol in rank_history:
                rank_history[symbol].append(ranks.get(symbol, float("nan")))

        previous = bars_by_day[sessions[-2]]
        current = bars_by_day[sessions[-1]]
        scores = {}
        for symbol, ranks in rank_history.items():
            previous_bar = previous.get(symbol)
            current_bar = current.get(symbol)
            rank_values = np.asarray(ranks, dtype=float)
            if previous_bar is None or current_bar is None or not np.isfinite(rank_values).all():
                continue
            previous_close = self._adjusted(previous_bar, "close")
            current_close = self._adjusted(current_bar, "close")
            previous_high = self._adjusted(previous_bar, "high")
            current_high = self._adjusted(current_bar, "high")
            if min(previous_close, current_close) <= 0:
                continue
            score = min(current_high / current_close, previous_high / previous_close) - float(
                np.std(rank_values, ddof=1)
            )
            if np.isfinite(score):
                scores[symbol] = score
        return scores

    def _f008(self, universe, sessions, current_universe, bars_by_day):
        current_bars = bars_by_day[sessions[-1]]
        amounts = {
            symbol: float(bar.amount)
            for symbol, bar in current_bars.items()
            if symbol in current_universe and np.isfinite(bar.amount)
        }
        amount_ranks = _percentile_ranks(amounts)
        scores = {}
        for symbol in universe:
            rank = amount_ranks.get(symbol)
            if rank is None:
                continue
            lows = []
            valid = True
            bars = [bars_by_day[session].get(symbol) for session in sessions]
            for end_index in range(2, len(bars)):
                current_low = bars[end_index]
                prior_low = bars[end_index - 2]
                if current_low is None or prior_low is None:
                    valid = False
                    break
                denominator = self._adjusted(prior_low, "low")
                numerator = self._adjusted(current_low, "low")
                if denominator <= 0:
                    valid = False
                    break
                lows.append(numerator / denominator - 1.0)
            if valid and len(lows) == F008_WINDOW:
                raw_score = rank * min(lows)
                if np.isfinite(raw_score):
                    scores[symbol] = -raw_score
        return scores

    def preprocess(self, values: dict[str, float]) -> dict[str, float]:
        return {symbol: score for symbol, score in values.items() if np.isfinite(score)}


def _percentile_ranks(values: dict[str, float]) -> dict[str, float]:
    finite = {symbol: value for symbol, value in values.items() if np.isfinite(value)}
    if not finite:
        return {}
    ranks = pd.Series(finite, dtype=float).rank(method="average", pct=True)
    return {symbol: float(rank) for symbol, rank in ranks.items()}


def create_factor(params: dict, name: str) -> Factor:
    variant = params.get("variant")
    if not isinstance(variant, str):
        raise ValueError("R-22 variant is required")
    benchmark = params.get("benchmark", "000300")
    if not isinstance(benchmark, str) or not benchmark:
        raise ValueError("R-22 benchmark must be a non-empty symbol")
    return GPDailyFactor(variant, name, benchmark)
