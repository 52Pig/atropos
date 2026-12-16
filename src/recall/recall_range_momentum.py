"""Cross-sectional range and lagged trend, scored after the signal close."""

from datetime import timedelta

import numpy as np
import pandas as pd

from .base import Factor


class RangeMomentum(Factor):
    """Require 61 consecutive sessions. Each column represents one eligible stock."""

    window = 61

    @staticmethod
    def scores(opens, highs, lows, closes, prices):
        valid = np.ones(prices.shape[1], dtype=bool)
        for field in (opens, highs, lows, prices):
            valid &= (np.isfinite(field) & (field > 0)).all(axis=0)
        valid &= ((highs >= opens) & (opens >= lows) & (highs >= closes) & (closes >= lows)).all(
            axis=0
        )
        result = np.full(len(valid), np.nan)
        if not valid.any():
            return result
        ranges = highs[:, valid] - lows[:, valid]
        long_range = (ranges[-60:] / opens[-60:, valid]).mean(axis=0)
        # Both intraday ratios use same-session prices, independent of adjustment.
        short_range = (ranges[-20:] / closes[-20:, valid]).mean(axis=0)
        trend = prices[-2, valid] / prices[0, valid] - 1
        components = pd.DataFrame({"long": long_range, "short": short_range, "trend": trend})
        result[valid] = components.rank(pct=True, method="average").mean(axis=1).to_numpy()
        return result

    def compute(self, universe, date, data_source):
        sessions = data_source.get_trading_days(date - timedelta(days=180), date)[-self.window :]
        if len(sessions) != self.window or sessions[-1] != date:
            return {}
        history = data_source.get_bars(universe, sessions[0], date)
        fields = np.full((5, self.window, len(universe)), np.nan)
        for j, symbol in enumerate(universe):
            bars = history.get(symbol, [])
            if [b.date for b in bars] != list(sessions):
                continue
            fields[:, :, j] = np.array(
                [(b.open, b.high, b.low, b.close, b.adjusted_close()) for b in bars]
            ).T
        return dict(zip(universe, self.scores(*fields)))


def create_factor(params: dict, name: str) -> Factor:
    return RangeMomentum(name=name, **params)
