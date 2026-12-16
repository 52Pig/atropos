"""High positive trailing P/E from the latest available snapshot."""

import math

from .base import Factor


class HighPE(Factor):
    def __init__(self, name: str = ""):
        super().__init__(name or "high_pe")

    def requires(self):
        return ["pe_ratio"]

    def compute(self, universe, date, data_source):
        scores = dict.fromkeys(universe, math.nan)
        facts = data_source.get_fundamentals(universe, date, self.requires())
        for symbol in universe:
            value = facts.get(symbol, {}).get("pe_ratio")
            if value is None or not math.isfinite(value) or value <= 0:
                continue
            scores[symbol] = math.log(value)
        return scores


def create_factor(params: dict, name: str) -> Factor:
    return HighPE(name=name, **params)
