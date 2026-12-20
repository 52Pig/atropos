"""PIT minute features for the R-19 volatility-expansion research route."""

from __future__ import annotations

from collections.abc import Iterable

import math

import numpy as np

from backtest.recall_pipeline.intraday_price_elasticity_audit import SLOT_INDEX
from .base import Factor

EXPECTED_SLOTS = 236
MIN_COMPLETE_SLOTS = 225
MIN_VALID_RETURNS = 150
HISTORY_DAYS = 20
MIN_HISTORY_DAYS = 18
SMALL_DENOMINATOR = 1e-4


def compute_current_features(rows: Iterable[list], *, signal_date: str) -> dict | None:
    """Parse one PIT session and return quality-aware realized volatility features."""
    close = np.full(EXPECTED_SLOTS, np.nan)
    amount = np.full(EXPECTED_SLOTS, np.nan)
    present = np.zeros(EXPECTED_SLOTS, dtype=bool)
    duplicate = False
    for row in rows:
        if len(row) < 7:
            continue
        stamp = str(row[0])
        if len(stamp) != 14 or not stamp.isdigit() or stamp[:8] != signal_date:
            continue
        if stamp[12:] != "00":
            continue
        slot = SLOT_INDEX.get(stamp[8:12])
        if slot is None:
            continue
        if present[slot]:
            duplicate = True
            continue
        try:
            op, cls, hi, lo, value = (float(row[index]) for index in (1, 2, 3, 4, 6))
        except (TypeError, ValueError, OverflowError):
            continue
        if not all(math.isfinite(v) and v > 0 for v in (op, cls, hi, lo)):
            continue
        if hi < max(op, cls) or lo > min(op, cls) or hi < lo:
            continue
        present[slot] = True
        close[slot] = cls
        amount[slot] = value if math.isfinite(value) and value >= 0 else np.nan
    complete_slot_count = int(np.isfinite(close).sum())
    if duplicate or complete_slot_count < MIN_COMPLETE_SLOTS:
        return {
            "valid": False,
            "reject_reason": "incomplete_or_duplicate_minutes",
            "complete_slot_count": complete_slot_count,
            "valid_return_count": 0,
            "rv": math.nan,
            "amount": math.nan,
        }
    returns: list[float] = []
    for start, end in ((0, 120), (120, EXPECTED_SLOTS)):
        for previous, current in zip(range(start, end - 1), range(start + 1, end)):
            if np.isfinite(close[previous]) and np.isfinite(close[current]):
                returns.append(float(close[current] / close[previous] - 1.0))
    valid_return_count = len(returns)
    if valid_return_count < MIN_VALID_RETURNS:
        return {
            "valid": False,
            "reject_reason": "insufficient_valid_returns",
            "complete_slot_count": complete_slot_count,
            "valid_return_count": valid_return_count,
            "rv": math.nan,
            "amount": math.nan,
        }
    values = np.asarray(returns, dtype=float)
    return {
        "valid": True,
        "reject_reason": "",
        "complete_slot_count": complete_slot_count,
        "valid_return_count": valid_return_count,
        "rv": float(np.sqrt(np.sum(values * values))),
        "rv_up": float(np.sqrt(np.sum(values[values > 0] ** 2))),
        "rv_down": float(np.sqrt(np.sum(values[values < 0] ** 2))),
        "amount": float(np.nansum(amount)) if np.isfinite(amount).any() else math.nan,
    }


def compute_expansion_scores(history: list[dict], current: dict) -> dict[str, float]:
    """Return the four frozen R-19 scores from T-1 history and T-day features."""
    invalid = {
        "r19_expansion_rank": math.nan,
        "r19_expansion_yesterday": math.nan,
        "r19_expansion_yesterday_090": math.nan,
        "r19_expansion_yesterday_075": math.nan,
        "r19_expansion_raw": math.nan,
        "r19_total_volatility_control": math.nan,
    }
    if not current.get("valid") or len(history) < HISTORY_DAYS:
        return invalid
    values = [item.get("rv", math.nan) for item in history[-HISTORY_DAYS:]]
    valid = np.asarray([value for value in values if math.isfinite(value) and value > 0])
    if len(valid) < MIN_HISTORY_DAYS:
        return invalid
    denominator = float(np.median(valid))
    if not math.isfinite(denominator) or denominator <= 0 or denominator < SMALL_DENOMINATOR:
        return invalid
    recent = values[-5:]
    if len(recent) != 5 or not all(math.isfinite(value) and value > 0 for value in recent):
        return invalid
    current_rv = float(current["rv"])
    if not math.isfinite(current_rv) or current_rv <= 0:
        return invalid
    expansion = math.log(current_rv / denominator)
    previous_rv = values[-1]
    low_five = float(np.median(recent)) <= denominator
    return {
        "r19_expansion_rank": expansion if low_five and expansion > 0 else math.nan,
        "r19_expansion_yesterday": (
            expansion if previous_rv <= denominator and expansion > 0 else math.nan
        ),
        "r19_expansion_yesterday_090": (
            expansion if previous_rv <= denominator * 0.90 and expansion > 0 else math.nan
        ),
        "r19_expansion_yesterday_075": (
            expansion if previous_rv <= denominator * 0.75 and expansion > 0 else math.nan
        ),
        "r19_expansion_raw": expansion if expansion > 0 else math.nan,
        "r19_total_volatility_control": current_rv,
    }


class VolatilityExpansionFactor(Factor):
    """Standard Factor adapter for the published-ready R-19 main route."""

    def __init__(self, name: str = "r19_expansion_rank"):
        super().__init__(name)

    def compute(self, universe, date, data_source):
        raise NotImplementedError(
            "R-19 requires the PIT-minute research runner. Use volatility_expansion_research."
        )


def create_factor(params: dict, name: str) -> Factor:
    del params
    return VolatilityExpansionFactor(name=name)
