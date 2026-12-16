"""Traded value relative to the latest available float capitalization."""

import math

from .base import Factor


class FloatActivity(Factor):
    def __init__(self, name: str = ""):
        super().__init__(name or "float_activity")

    def requires(self):
        return ["market_cap"]

    def compute(self, universe, date, data_source):
        scores = dict.fromkeys(universe, math.nan)
        facts = data_source.get_fundamentals(universe, date, self.requires())
        for symbol in universe:
            value = facts.get(symbol, {}).get("market_cap")
            if value is None or not math.isfinite(value) or value <= 0:
                continue
            bar = data_source.get_bar(symbol, date)
            if bar is None or bar.volume <= 0 or not math.isfinite(bar.amount) or bar.amount <= 0:
                continue
            scores[symbol] = math.log(bar.amount) - math.log(value)
        return scores


def create_factor(params: dict, name: str) -> Factor:
    return FloatActivity(name=name, **params)
