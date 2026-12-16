"""One independent Momentum factor recall route."""

from .base import Factor
from datetime import timedelta


class Momentum(Factor):
    """Trailing return over N days, skipping the most recent M days.

    Standard momentum factor: high past returns predict high future returns.
    For A-shares, skipping the most recent day avoids the short-term reversal
    effect that is common in Chinese markets.
    """

    def __init__(self, days: int = 20, skip_recent: int = 1, name: str = ""):
        super().__init__(name or f"Momentum_{days}d")
        self.days = days
        self.skip_recent = skip_recent

    def compute(self, universe, date, data_source) -> dict[str, float]:
        result = {}
        earliest = date - timedelta(days=(self.days + self.skip_recent + 5) * 4)
        for sym in universe:
            bars = data_source.get_bars([sym], earliest, date).get(sym, [])
            end_index = len(bars) - self.skip_recent - 1
            start_index = end_index - self.days
            if start_index >= 0:
                start_price = bars[start_index].adjusted_close()
                end_price = bars[end_index].adjusted_close()
            else:
                start_price = 0.0
                end_price = 0.0
            if start_price > 0 and end_price > 0:
                result[sym] = (end_price / start_price) - 1.0
            else:
                result[sym] = float("nan")
        return result

    def _offset_date(self, d, offset):
        cur = d
        count = abs(offset)
        step = -1 if offset < 0 else 1
        while count > 0:
            cur += timedelta(days=step)
            if cur.weekday() < 5:
                count -= 1
        return cur


def create_factor(params: dict, name: str) -> Factor:
    return Momentum(name=name, **params)
