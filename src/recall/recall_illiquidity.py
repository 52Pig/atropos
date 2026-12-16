"""One independent Illiquidity factor recall route."""

from .base import Factor
from datetime import timedelta
import numpy as np


class Illiquidity(Factor):
    """Amihud illiquidity measure: average |return| / volume.

    Higher illiquidity = higher expected return (illiquidity premium).
    """

    def __init__(self, days: int = 20, name: str = ""):
        super().__init__(name or f"Illiquidity_{days}d")
        self.days = days

    def compute(self, universe, date, data_source) -> dict[str, float]:
        result = {}
        for sym in universe:
            bars = data_source.get_bars([sym], date - timedelta(days=self.days * 2), date).get(
                sym, []
            )
            if len(bars) < 5:
                result[sym] = float("nan")
                continue
            ratios = []
            for i in range(1, len(bars)):
                b_prev, b = bars[i - 1], bars[i]
                previous_close = b_prev.adjusted_close()
                current_close = b.adjusted_close()
                amount = b.amount
                if b.price_mode == "adjusted" and b.adj_factor > 0:
                    amount /= b.adj_factor
                if previous_close > 0 and amount > 0:
                    rtn = abs(current_close / previous_close - 1)
                    ratios.append(rtn / amount * 1e8)
            result[sym] = float(np.mean(ratios)) if ratios else float("nan")
        return result


def create_factor(params: dict, name: str) -> Factor:
    return Illiquidity(name=name, **params)
