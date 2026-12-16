"""One independent Turnover factor recall route."""

from .base import Factor
from datetime import timedelta
import numpy as np


class Turnover(Factor):
    """Average daily turnover ratio over N days.

    Lower turnover is associated with higher future returns in A-shares
    (illiquidity premium).
    """

    def __init__(self, days: int = 5, name: str = ""):
        super().__init__(name or f"Turnover_{days}d")
        self.days = days

    def compute(self, universe, date, data_source) -> dict[str, float]:
        result = {}
        for sym in universe:
            bars = data_source.get_bars([sym], date - timedelta(days=self.days * 2), date).get(
                sym, []
            )
            if len(bars) < 3:
                result[sym] = float("nan")
                continue
            turnovers = []
            for b in bars[-self.days :]:
                if b.volume > 0:
                    turnovers.append(b.volume)
            if turnovers:
                result[sym] = -float(np.mean(turnovers))  # invert
            else:
                result[sym] = float("nan")
        return result


def create_factor(params: dict, name: str) -> Factor:
    return Turnover(name=name, **params)
