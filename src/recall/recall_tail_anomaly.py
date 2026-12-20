"""PIT-minute features for the R-11 tail price/amount anomaly study."""

from __future__ import annotations

from collections.abc import Iterable
import math

import numpy as np

from backtest.recall_pipeline.intraday_price_elasticity_audit import SLOT_INDEX
from .base import Factor

EXPECTED_SLOTS = 236
TAIL_START = 210
TAIL_PREVIOUS = 209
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
    tail_amount = float(np.nansum(amounts[TAIL_START:]))
    if total_amount <= 0 or tail_amount <= 0:
        return {
            "valid": False,
            "reject_reason": "zero_amount",
            "complete_slot_count": complete_slots,
            "valid_return_count": len(returns),
        }
    values = np.asarray(returns, dtype=float)
    tail_values = values[TAIL_START - 1 :]
    tail_return = float(closes[-1] / closes[TAIL_PREVIOUS] - 1.0)
    tail_impact = float(
        np.sum(np.asarray(return_amounts)[TAIL_START - 1 :] * np.abs(tail_values)) / tail_amount
    )
    tail_range = float(
        (np.nanmax(highs[TAIL_START:]) - np.nanmin(lows[TAIL_START:])) / opens[TAIL_START]
    )
    return {
        "valid": True,
        "reject_reason": "",
        "complete_slot_count": complete_slots,
        "valid_return_count": len(returns),
        "tail_share": tail_amount / total_amount,
        "tail_return": tail_return,
        "tail_impact": tail_impact,
        "tail_range": tail_range,
        "close_position": float(
            (closes[-1] - np.nanmin(lows)) / (np.nanmax(highs) - np.nanmin(lows))
        )
        if np.nanmax(highs) > np.nanmin(lows)
        else math.nan,
        "total_amount": total_amount,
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
        "r11_tail_activity": math.nan,
        "r11_tail_response": math.nan,
        "r11_tail_stable_response": math.nan,
        "r11_tail_amount_control": math.nan,
    }
    if not current.get("valid") or len(history) < HISTORY_DAYS:
        return invalid
    recent = history[-HISTORY_DAYS:]
    if any(not item.get("valid") for item in recent):
        return invalid
    tail_share = [float(item["tail_share"]) for item in recent]
    tail_return = [float(item["tail_return"]) for item in recent]
    tail_impact = [float(item["tail_impact"]) for item in recent]
    if any(not math.isfinite(value) for value in tail_share + tail_return + tail_impact):
        return invalid
    activity_score = _z(float(current["tail_share"]), tail_share)
    return_score = _z(float(current["tail_return"]), tail_return)
    impact_score = _z(-float(current["tail_impact"]), [-value for value in tail_impact])
    if not all(math.isfinite(value) for value in (activity_score, return_score, impact_score)):
        return invalid
    response = activity_score + return_score
    stable = (
        response
        if float(current["tail_return"]) >= -0.002
        and float(current["close_position"]) >= 0.6
        and float(current["tail_impact"]) <= float(np.median(tail_impact))
        else math.nan
    )
    return {
        "r11_tail_activity": activity_score,
        "r11_tail_response": response,
        "r11_tail_stable_response": stable,
        "r11_tail_amount_control": activity_score,
    }


class TailAnomalyFactor(Factor):
    def compute(self, universe, date, data_source):
        raise NotImplementedError("R-11 requires the PIT-minute research runner.")


def create_factor(params: dict, name: str) -> Factor:
    del params
    return TailAnomalyFactor(name=name)
