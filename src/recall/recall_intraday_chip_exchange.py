"""PIT-minute price-distribution features for R-03 research."""

from __future__ import annotations

import math

import numpy as np

from backtest.recall_pipeline.intraday_price_elasticity_audit import SLOT_INDEX
from .base import Factor

EXPECTED_SLOTS = 236
MIN_COMPLETE_SLOTS = 225
HISTORY_DAYS = 20
MIN_HISTORY_DAYS = 18
SMALL_DENOMINATOR = 1e-8


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    return float(sorted_values[np.searchsorted(cumulative, quantile * cumulative[-1], side="left")])


def compute_current_features(rows, *, signal_date: str) -> dict | None:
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
    complete = int(np.isfinite(closes).sum())
    if duplicate or complete < MIN_COMPLETE_SLOTS:
        return {"valid": False, "reject_reason": "incomplete_or_duplicate_minutes"}
    total = float(np.nansum(amounts))
    if not math.isfinite(total) or total <= 0:
        return {"valid": False, "reject_reason": "zero_daily_amount"}
    valid = np.isfinite(closes) & np.isfinite(amounts)
    if int(valid.sum()) < MIN_COMPLETE_SLOTS:
        return {"valid": False, "reject_reason": "insufficient_amount_observations"}
    prices, weights = closes[valid], amounts[valid]
    vwap = float(np.sum(prices * weights) / total)
    mad = float(np.sum(np.abs(prices - vwap) * weights) / total)
    q10 = _weighted_quantile(prices, weights, 0.10)
    q90 = _weighted_quantile(prices, weights, 0.90)
    band = q90 - q10
    last_close = float(closes[-1])
    session_high, session_low = float(np.nanmax(highs)), float(np.nanmin(lows))
    return {
        "valid": True,
        "complete_slot_count": complete,
        "total_amount": total,
        "vwap": vwap,
        "price_mad": mad,
        "price_band": band,
        "activity": total,
        "close_position": (
            (last_close - session_low) / (session_high - session_low)
            if session_high > session_low
            else math.nan
        ),
    }


def _z(value: float, history: list[float]) -> float:
    values = np.asarray([item for item in history if math.isfinite(item)], dtype=float)
    if len(values) < MIN_HISTORY_DAYS:
        return math.nan
    std = float(np.std(values))
    if not math.isfinite(std) or std <= SMALL_DENOMINATOR:
        return math.nan
    return (value - float(np.mean(values))) / std


def compute_scores(history: list[dict], current: dict) -> dict[str, float]:
    invalid = {
        "r03_chip_exchange": math.nan,
        "r03_price_band": math.nan,
        "r03_activity_control": math.nan,
        "r03_mad_control": math.nan,
    }
    if not current.get("valid") or len(history) < HISTORY_DAYS:
        return invalid
    recent = history[-HISTORY_DAYS:]
    if any(not item.get("valid") for item in recent):
        return invalid
    amounts = [float(item["total_amount"]) for item in recent]
    bands = [float(item["price_band"]) for item in recent]
    mads = [float(item["price_mad"]) for item in recent]
    median_amount, median_band = float(np.median(amounts)), float(np.median(bands))
    if median_amount <= SMALL_DENOMINATOR or median_band <= SMALL_DENOMINATOR:
        return invalid
    activity = float(current["total_amount"]) / median_amount
    if activity <= 0:
        return invalid
    activity_score = _z(math.log(activity), [math.log(value / median_amount) for value in amounts])
    band_ratio = float(current["price_band"]) / median_band
    band_score = _z(-band_ratio, [-value / median_band for value in bands])
    mad_ratio = float(current["price_mad"]) / max(float(np.median(mads)), SMALL_DENOMINATOR)
    mad_score = _z(
        -mad_ratio, [-value / max(float(np.median(mads)), SMALL_DENOMINATOR) for value in mads]
    )
    if not all(math.isfinite(value) for value in (activity_score, band_score, mad_score)):
        return invalid
    common = activity >= 2.0
    narrow = float(current["price_band"]) < median_band
    strong_close = (
        math.isfinite(float(current["close_position"])) and current["close_position"] >= 0.7
    )
    score = activity_score + band_score
    return {
        "r03_chip_exchange": score if common and narrow and strong_close else math.nan,
        "r03_price_band": score if common and narrow else math.nan,
        "r03_activity_control": math.log(activity) if common else math.nan,
        "r03_mad_control": (activity_score + mad_score)
        if common and float(current["price_mad"]) < float(np.median(mads))
        else math.nan,
    }


class IntradayChipExchangeFactor(Factor):
    def compute(self, universe, date, data_source):
        raise NotImplementedError("R-03 requires the PIT-minute research runner.")


def create_factor(params: dict, name: str) -> Factor:
    del params
    return IntradayChipExchangeFactor(name=name)
