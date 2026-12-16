"""One independent RSI factor recall route."""

from .base import Factor
from datetime import timedelta
import numpy as np


class RSI(Factor):
    """Relative Strength Index.

    Standard 14-day RSI. Values near 30 (oversold) get high scores,
    values near 70 (overbought) get low scores. Sign is inverted.
    """

    def __init__(self, days: int = 14, name: str = ""):
        super().__init__(name or f"RSI_{days}d")
        self.days = days

    def compute(self, universe, date, data_source) -> dict[str, float]:
        result = {}
        lookback = self.days * 3
        for sym in universe:
            bars = data_source.get_bars([sym], date - timedelta(days=lookback), date).get(sym, [])
            if len(bars) < self.days + 1:
                result[sym] = float("nan")
                continue
            closes = np.array([b.adjusted_close() for b in bars])
            deltas = np.diff(closes)
            gains = np.where(deltas > 0, deltas, 0)
            losses = np.where(deltas < 0, -deltas, 0)
            avg_gain = float(np.mean(gains[-self.days :]))
            avg_loss = float(np.mean(losses[-self.days :]))
            if avg_loss > 0:
                rs = avg_gain / avg_loss
                rsi = 100.0 - (100.0 / (1.0 + rs))
            else:
                rsi = 100.0
            result[sym] = -(rsi - 50.0) / 50.0  # center and invert
        return result


def create_factor(params: dict, name: str) -> Factor:
    return RSI(name=name, **params)
