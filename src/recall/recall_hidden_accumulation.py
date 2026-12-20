"""PIT-minute features for the R-02 hidden-accumulation proxy study."""

from __future__ import annotations

from collections.abc import Iterable
import math

import numpy as np

from backtest.recall_pipeline.intraday_price_elasticity_audit import SLOT_INDEX
from .base import Factor

EXPECTED_SLOTS = 236
MIN_COMPLETE_SLOTS = 225
MIN_VALID_RETURNS = 180
HISTORY_DAYS = 20
MIN_HISTORY_DAYS = 18
SMALL_DENOMINATOR = 1e-8


def compute_current_features(rows: Iterable[list], *, signal_date: str) -> dict | None:
    opens = np.full(EXPECTED_SLOTS, np.nan)
    closes = np.full(EXPECTED_SLOTS, np.nan)
    highs = np.full(EXPECTED_SLOTS, np.nan)
    lows = np.full(EXPECTED_SLOTS, np.nan)
    amounts = np.full(EXPECTED_SLOTS, np.nan)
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
            op, cls, hi, lo, amount = (float(row[index]) for index in (1, 2, 3, 4, 6))
        except (TypeError, ValueError, OverflowError):
            continue
        if not all(math.isfinite(value) and value > 0 for value in (op, cls, hi, lo)):
            continue
        if hi < max(op, cls) or lo > min(op, cls) or hi < lo:
            continue
        present[slot] = True
        opens[slot], closes[slot], highs[slot], lows[slot] = op, cls, hi, lo
        amounts[slot] = amount if math.isfinite(amount) and amount >= 0 else np.nan

    complete_slots = int(np.isfinite(closes).sum())
    if duplicate or complete_slots < MIN_COMPLETE_SLOTS:
        return {
            "valid": False,
            "reject_reason": "incomplete_or_duplicate_minutes",
            "complete_slot_count": complete_slots,
            "valid_return_count": 0,
        }

    returns: list[float] = []
    return_amounts: list[float] = []
    for start, end in ((0, 120), (120, EXPECTED_SLOTS)):
        for previous, current in zip(range(start, end - 1), range(start + 1, end)):
            if np.isfinite(closes[previous]) and np.isfinite(closes[current]):
                returns.append(float(closes[current] / closes[previous] - 1.0))
                return_amounts.append(
                    float(amounts[current]) if np.isfinite(amounts[current]) else 0.0
                )
    if len(returns) < MIN_VALID_RETURNS:
        return {
            "valid": False,
            "reject_reason": "insufficient_valid_returns",
            "complete_slot_count": complete_slots,
            "valid_return_count": len(returns),
        }

    total_amount = float(np.nansum(amounts))
    if not math.isfinite(total_amount) or total_amount <= 0:
        return {
            "valid": False,
            "reject_reason": "missing_positive_amount",
            "complete_slot_count": complete_slots,
            "valid_return_count": len(returns),
        }
    values = np.asarray(returns, dtype=float)
    first_open = float(opens[0])
    last_close = float(closes[-1])
    session_high = float(np.nanmax(highs))
    session_low = float(np.nanmin(lows))
    price_range = (session_high - session_low) / first_open
    weighted_abs_return = float(np.sum(np.asarray(return_amounts) * np.abs(values)))
    weighted_abs_return /= total_amount
    down_share = float(np.mean(values < 0))
    close_position = (
        (last_close - session_low) / (session_high - session_low)
        if session_high > session_low
        else math.nan
    )
    return {
        "valid": True,
        "reject_reason": "",
        "complete_slot_count": complete_slots,
        "valid_return_count": len(returns),
        "slot_amounts": amounts.tolist(),
        "total_amount": total_amount,
        "weighted_abs_return": weighted_abs_return,
        "price_range": price_range,
        "session_return": last_close / first_open - 1.0,
        "down_share": down_share,
        "close_position": close_position,
    }


def _z(value: float, history: list[float]) -> float:
    values = np.asarray([item for item in history if math.isfinite(item)], dtype=float)
    if len(values) < MIN_HISTORY_DAYS:
        return math.nan
    std = float(np.std(values, ddof=0))
    if not math.isfinite(std) or std <= SMALL_DENOMINATOR:
        return math.nan
    return (value - float(np.mean(values))) / std


def compute_scores(history: list[dict], current: dict) -> dict[str, float]:
    invalid = {
        "r02_hidden_accumulation": math.nan,
        "r02_narrow_volume": math.nan,
        "r02_without_narrow": math.nan,
        "r02_activity_control": math.nan,
    }
    if not current.get("valid") or len(history) < HISTORY_DAYS:
        return invalid
    recent = history[-HISTORY_DAYS:]
    if any(not item.get("valid") for item in recent):
        return invalid
    amount_history = [float(item["total_amount"]) for item in recent]
    w_history = [float(item["weighted_abs_return"]) for item in recent]
    range_history = [float(item["price_range"]) for item in recent]
    if any(not math.isfinite(value) or value <= 0 for value in amount_history):
        return invalid
    median_amount = float(np.median(amount_history))
    median_w = float(np.median(w_history))
    median_range = float(np.median(range_history))
    if median_amount <= SMALL_DENOMINATOR or median_w <= 0 or median_range <= 0:
        return invalid
    activity = float(current["total_amount"]) / median_amount
    log_activity = math.log(activity) if activity > 0 else math.nan
    narrow_score = _z(-float(current["weighted_abs_return"]), [-value for value in w_history])
    activity_score = _z(log_activity, [math.log(value / median_amount) for value in amount_history])
    if not math.isfinite(narrow_score) or not math.isfinite(activity_score):
        return invalid
    score = activity_score + narrow_score
    common = (
        activity >= 2.0
        and float(current["price_range"]) <= 1.5 * median_range
        and float(current["session_return"]) >= -0.005
        and float(current["down_share"]) <= 0.65
    )
    narrow = float(current["weighted_abs_return"]) < median_w
    strong_close = (
        math.isfinite(float(current["close_position"])) and current["close_position"] >= 0.7
    )
    return {
        "r02_hidden_accumulation": score if common and narrow and strong_close else math.nan,
        "r02_narrow_volume": score if common and narrow else math.nan,
        "r02_without_narrow": activity_score if common and strong_close else math.nan,
        "r02_activity_control": log_activity if activity > 0 else math.nan,
    }


class HiddenAccumulationFactor(Factor):
    def compute(self, universe, date, data_source):
        raise NotImplementedError("R-02 requires the PIT-minute research runner.")


def create_factor(params: dict, name: str) -> Factor:
    del params
    return HiddenAccumulationFactor(name=name)
