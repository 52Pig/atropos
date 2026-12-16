"""One independent ValueEP factor recall route."""

from .base import Factor


class ValueEP(Factor):
    """Earnings-to-price ratio (inverse P/E).

    Higher E/P means cheaper valuation, predicting higher returns.
    """

    def __init__(self, name: str = ""):
        super().__init__(name or "Value_EP")

    def requires(self) -> list[str]:
        return ["pe_ratio"]

    def compute(self, universe, date, data_source) -> dict[str, float]:
        result = {}
        fundamentals = data_source.get_fundamentals(universe, date, ["pe_ratio"])
        for sym in universe:
            pe = fundamentals.get(sym, {}).get("pe_ratio", 0)
            if pe and pe > 0:
                result[sym] = 1.0 / pe
            else:
                result[sym] = float("nan")
        return result


def create_factor(params: dict, name: str) -> Factor:
    return ValueEP(name=name, **params)
