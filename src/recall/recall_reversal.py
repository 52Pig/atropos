"""One independent Reversal factor recall route."""

from .base import Factor
from datetime import timedelta


class Reversal(Factor):
    """Short-term reversal: stocks that dropped recently tend to bounce.

    Standard 5-day reversal factor.
    """

    def __init__(self, days: int = 5, name: str = ""):
        super().__init__(name or f"Reversal_{days}d")
        self.days = days

    def compute(self, universe, date, data_source) -> dict[str, float]:
        result = {}
        for sym in universe:
            bars = data_source.get_bars([sym], date - timedelta(days=self.days * 2), date).get(
                sym, []
            )
            if (
                len(bars) >= self.days + 1
                and bars[-1].adjusted_close() > 0
                and bars[-self.days - 1].adjusted_close() > 0
            ):
                rtn = bars[-1].adjusted_close() / bars[-self.days - 1].adjusted_close() - 1
                result[sym] = -rtn  # invert: losers become winners
            else:
                result[sym] = float("nan")
        return result


def create_factor(params: dict, name: str) -> Factor:
    return Reversal(name=name, **params)
