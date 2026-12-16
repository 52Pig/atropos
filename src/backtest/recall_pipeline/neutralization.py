"""Cross-sectional removal of market-cap and industry exposures."""

from __future__ import annotations

import math
from datetime import date

import numpy as np


def neutralize_scores(
    scores: dict[str, float],
    day: date,
    data_source,
    method: str,
) -> dict[str, float]:
    """Return OLS residuals using exposures available on the signal date."""
    if method == "none" or not scores:
        return scores

    symbols = sorted(scores)
    columns = [np.ones(len(symbols), dtype=np.float64)]
    if method in {"market_cap", "market_cap_and_industry"}:
        fundamentals = data_source.get_fundamentals(symbols, day, ["market_cap"])
        log_market_caps = []
        for symbol in symbols:
            market_cap = fundamentals.get(symbol, {}).get("market_cap")
            if market_cap is None or not math.isfinite(float(market_cap)) or market_cap <= 0:
                raise ValueError(
                    f"Missing valid point-in-time market_cap for {symbol} on {day} "
                    "while recall_pipeline.neutralization uses market_cap"
                )
            log_market_caps.append(math.log(float(market_cap)))
        columns.append(np.asarray(log_market_caps, dtype=np.float64))

    if method in {"industry", "market_cap_and_industry"}:
        industries = {symbol: data_source.get_sector(symbol, day) for symbol in symbols}
        missing = [symbol for symbol, industry in industries.items() if not industry]
        if missing:
            sample = ", ".join(missing[:5])
            raise ValueError(
                f"Missing point-in-time industry for {len(missing)} symbols on {day} "
                f"while recall_pipeline.neutralization uses industry: {sample}"
            )
        categories = sorted(set(industries.values()))
        for category in categories[1:]:
            columns.append(
                np.asarray(
                    [1.0 if industries[symbol] == category else 0.0 for symbol in symbols],
                    dtype=np.float64,
                )
            )

    design = np.column_stack(columns)
    values = np.asarray([scores[symbol] for symbol in symbols], dtype=np.float64)
    residuals = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    return {symbol: float(residual) for symbol, residual in zip(symbols, residuals)}
