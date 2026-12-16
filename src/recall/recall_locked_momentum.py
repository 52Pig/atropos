"""Discount trend driven by single-price rallies. No forward data is required."""

from datetime import timedelta

import numpy as np
import pandas as pd

from .base import Factor


class LockedMomentum(Factor):
    """60-session trend, penalizing one-price jumps and favoring active trading."""

    window = 62

    @staticmethod
    def scores(high, low, amount, prices):
        result = np.full(prices.shape[1], np.nan)
        good = (np.isfinite(prices) & (prices > 0)).all(axis=0)
        good &= (np.isfinite(high) & np.isfinite(low) & (high >= low) & (low > 0)).all(axis=0)
        good &= (np.isfinite(amount[-20:]) & (amount[-20:] > 0)).all(axis=0)
        if not good.any():
            return result
        p = prices[:, good]
        jump = p[-60:] / p[-61:-1] >= 1.09
        flat = np.rint(high[-60:, good] * 100) == np.rint(low[-60:, good] * 100)
        locked = np.minimum((jump & flat).sum(axis=0), 3)
        turnover = pd.Series(amount[-20:, good].mean(axis=0)).rank(pct=True).to_numpy()
        result[good] = np.log(p[-2] / p[0]) - 0.08 * locked + 0.15 * (turnover - 0.5)
        return result

    def compute(self, universe, date, data_source):
        sessions = data_source.get_trading_days(date - timedelta(days=180), date)[-self.window :]
        if len(sessions) != self.window or sessions[-1] != date:
            return {}
        history = data_source.get_bars(universe, sessions[0], date)
        fields = np.full((4, self.window, len(universe)), np.nan)
        for j, symbol in enumerate(universe):
            bars = history.get(symbol, [])
            if [b.date for b in bars] == list(sessions):
                fields[:, :, j] = np.array(
                    [(b.high, b.low, b.amount, b.adjusted_close()) for b in bars]
                ).T
        return dict(zip(universe, self.scores(*fields)))


def create_factor(params: dict, name: str) -> Factor:
    return LockedMomentum(name=name, **params)
