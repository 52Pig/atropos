"""One independent Size factor recall route."""

from .base import Factor
import math


class Size(Factor):
    """Log market cap factor.

    Smaller stocks tend to outperform in A-shares (size premium).
    Sign is inverted so higher score = smaller cap = higher expected return.
    """

    def __init__(self, name: str = ""):
        super().__init__(name or "Size")

    def requires(self) -> list[str]:
        return ["market_cap"]

    def compute(self, universe, date, data_source) -> dict[str, float]:
        result = {}
        fundamentals = data_source.get_fundamentals(universe, date, ["market_cap"])
        for sym in universe:
            mcap = fundamentals.get(sym, {}).get("market_cap", 0)
            if mcap > 0:
                result[sym] = -math.log(mcap)  # invert: smaller = higher score
            else:
                result[sym] = float("nan")
        return result


def create_factor(params: dict, name: str) -> Factor:
    return Size(name=name, **params)
