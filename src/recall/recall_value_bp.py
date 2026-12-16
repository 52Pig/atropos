"""One independent ValueBP factor recall route."""

from .base import Factor


class ValueBP(Factor):
    """Book-to-price ratio (inverse P/B).

    Higher B/P means cheaper valuation.
    """

    def __init__(self, name: str = ""):
        super().__init__(name or "Value_BP")

    def requires(self) -> list[str]:
        return ["pb_ratio"]

    def compute(self, universe, date, data_source) -> dict[str, float]:
        result = {}
        fundamentals = data_source.get_fundamentals(universe, date, ["pb_ratio"])
        for sym in universe:
            pb = fundamentals.get(sym, {}).get("pb_ratio", 0)
            if pb and pb > 0:
                result[sym] = 1.0 / pb
            else:
                result[sym] = float("nan")
        return result


def create_factor(params: dict, name: str) -> Factor:
    return ValueBP(name=name, **params)
