"""Close discount to the same session traded average price."""

import math

from .base import Factor


class CostDiscount(Factor):
    def __init__(self, name: str = ""):
        super().__init__(name or "cost_discount")

    def compute(self, universe, date, data_source):
        scores = dict.fromkeys(universe, math.nan)
        for symbol in universe:
            bar = data_source.get_bar(symbol, date)
            if bar is None or bar.volume <= 0 or not math.isfinite(bar.amount) or bar.amount <= 0:
                continue
            if (
                0 < bar.low <= bar.close <= bar.high
                and bar.low - 0.01 <= bar.amount / bar.volume <= bar.high + 0.01
            ):
                scores[symbol] = 1 - bar.close * bar.volume / bar.amount
        return scores


def create_factor(params: dict, name: str) -> Factor:
    return CostDiscount(name=name, **params)
