"""N-12 H1 signal, tradeability and deterministic daily selection."""

from __future__ import annotations

import numpy as np
import pandas as pd

COMPONENTS = (
    "range_width_20d",
    "range_width_60d",
    "volatility_20d",
    "amplitude",
)


def _features(bars: pd.DataFrame) -> pd.DataFrame:
    bars = bars.sort_values("date", kind="mergesort").copy()
    bars["date"] = pd.to_datetime(bars["date"], errors="raise")
    if bars["date"].duplicated().any():
        raise ValueError("duplicate daily bars")
    numeric = ["high", "low", "close", "volume", "adj_factor", "prev_close"]
    for column in numeric:
        bars[column] = pd.to_numeric(bars[column], errors="coerce")
    adjusted_close = bars["close"] * bars["adj_factor"]
    returns = adjusted_close.pct_change()
    prior_high_20 = bars["high"].shift(1).rolling(20, min_periods=20).max()
    prior_low_20 = bars["low"].shift(1).rolling(20, min_periods=20).min()
    prior_high_60 = bars["high"].shift(1).rolling(60, min_periods=60).max()
    prior_low_60 = bars["low"].shift(1).rolling(60, min_periods=60).min()
    return pd.DataFrame(
        {
            "date": bars["date"],
            "volume": bars["volume"],
            "range_width_20d": prior_high_20 / prior_low_20 - 1,
            "range_width_60d": prior_high_60 / prior_low_60 - 1,
            "volatility_20d": returns.rolling(20, min_periods=20).std(),
            "amplitude": (bars["high"] - bars["low"])
            / bars["prev_close"].where(bars["prev_close"] > 0),
        }
    )


def _rank_day(rows: list[dict[str, object]], top_k: int) -> list[dict[str, object]]:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return []
    for component in COMPONENTS:
        frame[component] = pd.to_numeric(frame[component], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=list(COMPONENTS)).copy()
    if frame.empty:
        return []
    for component in COMPONENTS:
        frame[f"pct_{component}"] = frame[component].rank(method="average", pct=True)
    score_columns = [f"pct_{component}" for component in COMPONENTS]
    frame["score"] = frame[score_columns].mean(axis=1)
    frame = frame.sort_values(["score", "symbol"], ascending=[False, True], kind="mergesort")
    return frame[["symbol", "score"]].head(top_k).to_dict("records")


def rejection_reason(st_status, volume, age):
    if st_status is None:
        return "unknown_st_status"
    if st_status:
        return "st"
    if not np.isfinite(float(volume)) or float(volume) <= 0:
        return "zero_volume"
    if age is None or age < 20:
        return "young_or_unknown_listing_age"
    return None
