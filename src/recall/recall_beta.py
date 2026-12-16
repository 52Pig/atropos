"""One independent Beta factor recall route."""

from .base import Factor
from datetime import timedelta
import numpy as np


class Beta(Factor):
    """Market beta factor.

    Low-beta stocks tend to outperform in A-shares. Sign inverted.
    """

    def __init__(self, days: int = 60, benchmark_symbol: str = "000300", name: str = ""):
        super().__init__(name or f"Beta_{days}d")
        self.days = days
        self.benchmark = benchmark_symbol

    def compute(self, universe, date, data_source) -> dict[str, float]:
        # Get benchmark returns
        bench_bars = data_source.get_bars(
            [self.benchmark], date - timedelta(days=self.days * 3), date
        ).get(self.benchmark, [])

        if len(bench_bars) < self.days + 1:
            return {sym: 0.0 for sym in universe}

        bench_closes = np.array([b.adjusted_close() for b in bench_bars])
        bench_ret = np.diff(bench_closes) / bench_closes[:-1]

        result = {}
        for sym in universe:
            bars = data_source.get_bars([sym], date - timedelta(days=self.days * 3), date).get(
                sym, []
            )
            if len(bars) < self.days + 1:
                result[sym] = 0.0
                continue
            closes = np.array([b.adjusted_close() for b in bars])
            rets = np.diff(closes) / closes[:-1]

            min_len = min(len(rets), len(bench_ret))
            if min_len >= 10:
                corr = np.corrcoef(rets[-min_len:], bench_ret[-min_len:])[0, 1]
                stock_std = float(np.std(rets[-min_len:]))
                bench_std = float(np.std(bench_ret[-min_len:]))
                if bench_std > 0:
                    beta_val = corr * stock_std / bench_std
                    result[sym] = -beta_val  # invert: low beta premium
                else:
                    result[sym] = float("nan")
            else:
                result[sym] = float("nan")
        return result


def create_factor(params: dict, name: str) -> Factor:
    return Beta(name=name, **params)
