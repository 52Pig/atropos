"""One independent Volatility factor recall route."""

from .base import Factor
from datetime import timedelta
import numpy as np


class Volatility(Factor):
    """Realized volatility over N days.

    Lower volatility tends to predict higher risk-adjusted returns in A-shares
    (low-volatility anomaly). Sign is inverted so higher score = higher expected return.
    """

    def __init__(self, days: int = 20, name: str = ""):
        super().__init__(name or f"Volatility_{days}d")
        self.days = days

    def compute(self, universe, date, data_source) -> dict[str, float]:
        result = {}
        lookback = self.days + 1
        for sym in universe:
            bars = data_source.get_bars([sym], date - timedelta(days=lookback * 2), date).get(
                sym, []
            )
            if len(bars) < max(5, self.days // 2):
                result[sym] = float("nan")
                continue
            closes = np.array([b.adjusted_close() for b in bars[-lookback:]])
            returns = np.diff(closes) / closes[:-1]
            if len(returns) >= 3:
                vol = float(np.std(returns, ddof=1))
                result[sym] = -vol  # invert: lower vol = higher expected return
            else:
                result[sym] = float("nan")
        return result


def create_factor(params: dict, name: str) -> Factor:
    return Volatility(name=name, **params)
