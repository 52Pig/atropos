"""Deterministic R-10 multi-period discount and price-action calculations."""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from datetime import date as DateType
import json
from pathlib import Path

import numpy as np

from backtest.recall_pipeline.intraday_price_elasticity_audit import (
    SLOT_INDEX,
    _partitions,
)
from .base import Factor


ROUTE_VERSION = "0.4.0"
ROUTE_ID = "r10_multi_period_discount"
TREND_ROUTE = "r10_trend_band"
DISCOUNT_ROUTE = "r10_trend_discount"
MAIN_ROUTE = "r10_discount_price_action"
MINUTE_SLOTS = 236
MINIMUM_VALID_SLOTS = 180
LONG_WINDOW = 676
MINIMUM_COVERAGE = 0.95
MAX_GAP = 5
PIVOT_RADIUS = 5
DISCOUNT_LOW = 0.50
DISCOUNT_HIGH = 0.70
DISCOUNT_CENTER = 0.618


@dataclass(frozen=True)
class RouteScore:
    """One frozen R-10 score and its diagnostics for a signal date."""

    score: float
    trend_strength: float
    drawdown_fraction: float | None
    swing_low: float | None
    swing_high: float | None
    swing_low_index: int | None
    swing_high_index: int | None
    pivot_confirmed_index: int | None
    reject_reason: str = ""


def score_routes(
    close_history: np.ndarray,
    high_history: np.ndarray,
    low_history: np.ndarray,
    current_close: np.ndarray,
    current_high: np.ndarray,
    current_low: np.ndarray,
) -> dict[str, RouteScore]:
    """Calculate the three frozen R-10 routes from T-day minute arrays.

    Arrays contain the most recent 676 expected minute slots, including T. NaN
    slots remain gaps and are never forward-filled or compressed into prices.
    """
    close_history = np.asarray(close_history, dtype=float)
    high_history = np.asarray(high_history, dtype=float)
    low_history = np.asarray(low_history, dtype=float)
    current_close = np.asarray(current_close, dtype=float)
    current_high = np.asarray(current_high, dtype=float)
    current_low = np.asarray(current_low, dtype=float)
    if close_history.size != LONG_WINDOW:
        raise ValueError("R-10 history must contain exactly 676 minute slots")
    if any(array.size != MINUTE_SLOTS for array in (current_close, current_high, current_low)):
        raise ValueError("R-10 current session must contain 236 minute slots")

    coverage = np.isfinite(close_history)
    if int(coverage.sum()) < MINIMUM_VALID_SLOTS:
        return _rejected("insufficient_minute_coverage")
    if float(coverage.mean()) < MINIMUM_COVERAGE or _longest_gap(~coverage) > MAX_GAP:
        return _rejected("insufficient_minute_coverage")
    if not np.isfinite(current_close[-1]) or current_close[-1] <= 0:
        return _rejected("invalid_ohlc")

    ma = {}
    for window in (12, 55, 144, 169, 288, 338, 576, 676):
        values = close_history[-window:]
        if len(values) != window or not np.isfinite(values).all():
            return _rejected("insufficient_minute_history")
        ma[window] = float(values.mean())
    d_short = ma[144] / ma[169] - 1.0
    d_mid = ma[288] / ma[338] - 1.0
    d_long = ma[576] / ma[676] - 1.0
    trend_strength = min(d_short, d_mid, d_long)
    trend_ok = d_short > 0 and d_mid > 0 and d_long > 0
    common = {
        "trend_strength": trend_strength,
        "drawdown_fraction": None,
        "swing_low": None,
        "swing_high": None,
        "swing_low_index": None,
        "swing_high_index": None,
        "pivot_confirmed_index": None,
    }
    if not trend_ok:
        return {
            name: RouteScore(score=score, reject_reason="no_trend_alignment", **common)
            for name, score in (
                (TREND_ROUTE, trend_strength),
                (DISCOUNT_ROUTE, float("nan")),
                (MAIN_ROUTE, float("nan")),
            )
        }

    trend = RouteScore(score=trend_strength, **common)
    result = {TREND_ROUTE: trend}
    swing = _latest_up_swing(close_history, high_history, low_history)
    if swing is None:
        return _rejected_with_trend(result, "no_confirmed_swing", trend_strength)
    low_index, high_index = swing
    low_value = float(low_history[low_index])
    high_value = float(high_history[high_index])
    drawdown = (high_value - float(current_close[-1])) / (high_value - low_value)
    discount_common = dict(
        trend_strength=trend_strength,
        drawdown_fraction=drawdown,
        swing_low=low_value,
        swing_high=high_value,
        swing_low_index=low_index,
        swing_high_index=high_index,
        pivot_confirmed_index=high_index + PIVOT_RADIUS,
    )
    if not np.isfinite(drawdown) or not DISCOUNT_LOW <= drawdown <= DISCOUNT_HIGH:
        return _rejected_with_trend(
            result, "outside_discount_zone", trend_strength, discount_common
        )
    discount_score = -abs(drawdown - DISCOUNT_CENTER)
    result[DISCOUNT_ROUTE] = RouteScore(score=discount_score, **discount_common)
    lows = current_low[-3:]
    prior_highs = current_high[-4:-1]
    action_ok = (
        np.isfinite(lows).all()
        and lows[0] >= lows[1] >= lows[2]
        and np.isfinite(prior_highs).all()
        and current_close[-1] > np.max(prior_highs)
        and ma[12] > ma[55]
    )
    result[MAIN_ROUTE] = RouteScore(
        score=discount_score if action_ok else float("nan"),
        reject_reason="" if action_ok else "price_action_not_confirmed",
        **discount_common,
    )
    return result


def _rejected(reason: str) -> dict[str, RouteScore]:
    return {
        route: RouteScore(
            score=float("nan"),
            trend_strength=float("nan"),
            drawdown_fraction=None,
            swing_low=None,
            swing_high=None,
            swing_low_index=None,
            swing_high_index=None,
            pivot_confirmed_index=None,
            reject_reason=reason,
        )
        for route in (TREND_ROUTE, DISCOUNT_ROUTE, MAIN_ROUTE)
    }


def _rejected_with_trend(
    result: dict[str, RouteScore],
    reason: str,
    trend_strength: float,
    common: dict | None = None,
) -> dict[str, RouteScore]:
    values = {
        "trend_strength": trend_strength,
        "drawdown_fraction": None,
        "swing_low": None,
        "swing_high": None,
        "swing_low_index": None,
        "swing_high_index": None,
        "pivot_confirmed_index": None,
    }
    if common:
        values.update(common)
    for route in (DISCOUNT_ROUTE, MAIN_ROUTE):
        result[route] = RouteScore(score=float("nan"), reject_reason=reason, **values)
    return result


def _longest_gap(mask: np.ndarray) -> int:
    longest = current = 0
    for value in mask:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def _latest_up_swing(
    close: np.ndarray, high: np.ndarray, low: np.ndarray
) -> tuple[int, int] | None:
    if len(close) <= 2 * PIVOT_RADIUS:
        return None
    center = slice(PIVOT_RADIUS, -PIVOT_RADIUS)
    pivot_low = np.isfinite(low[center])
    pivot_high = np.isfinite(high[center])
    for offset in range(1, PIVOT_RADIUS + 1):
        left_start = PIVOT_RADIUS - offset
        left_end = len(low) - PIVOT_RADIUS - offset
        right_start = PIVOT_RADIUS + offset
        right_end = len(low) - PIVOT_RADIUS + offset
        pivot_low &= low[center] <= low[left_start:left_end]
        pivot_low &= low[center] <= low[right_start:right_end]
        pivot_high &= high[center] >= high[left_start:left_end]
        pivot_high &= high[center] >= high[right_start:right_end]
    low_indices = np.flatnonzero(pivot_low) + PIVOT_RADIUS
    high_indices = np.flatnonzero(pivot_high) + PIVOT_RADIUS
    if not len(low_indices) or not len(high_indices):
        return None
    high_index = int(high_indices[-1])
    prior_lows = low_indices[low_indices < high_index]
    if not len(prior_lows):
        return None
    low_index = int(prior_lows[-1])
    if high[high_index] <= low[low_index]:
        return None
    return low_index, high_index


class TrendBandFactor(Factor):
    """Published R-10 A route backed by PIT minute partitions."""

    def __init__(self, minute_data_root: str, name: str):
        super().__init__(name)
        self.minute_data_root = Path(minute_data_root).expanduser().resolve()
        if not self.minute_data_root.is_dir():
            raise FileNotFoundError(
                f"PIT minute data directory does not exist: {self.minute_data_root}"
            )
        self.partition_paths, self.partition_dates = _partitions(self.minute_data_root)
        self.positions = {day: index for index, day in enumerate(self.partition_dates)}
        self.history: dict[str, deque[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        self.last_seen: dict[str, int] = {}
        self.last_position: int | None = None

    @staticmethod
    def _parse(
        record: dict, trade_day: DateType
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        day = trade_day.strftime("%Y%m%d")
        close = np.full(MINUTE_SLOTS, np.nan)
        high = np.full(MINUTE_SLOTS, np.nan)
        low = np.full(MINUTE_SLOTS, np.nan)
        present = np.zeros(MINUTE_SLOTS, dtype=bool)
        duplicate = False
        for row in record.get("d") or []:
            if len(row) < 5:
                continue
            stamp = str(row[0])
            if len(stamp) != 14 or not stamp.isdigit() or stamp[:8] != day or stamp[12:] != "00":
                continue
            slot = SLOT_INDEX.get(stamp[8:12])
            if slot is None:
                continue
            if present[slot]:
                duplicate = True
                continue
            try:
                op, cls, hi, lo = (float(row[index]) for index in (1, 2, 3, 4))
            except (TypeError, ValueError, OverflowError):
                continue
            if not all(np.isfinite(value) and value > 0 for value in (op, cls, hi, lo)):
                continue
            if hi < max(op, cls) or lo > min(op, cls) or hi < lo:
                continue
            present[slot] = True
            close[slot], high[slot], low[slot] = cls, hi, lo
        info = record.get("i") or {}
        certified = (
            info.get("trade_date") == day
            and info.get("feature_frequency") == "daily"
            and info.get("feature_cutoff") == "after_close"
            and info.get("front_adjusted") is False
            and info.get("adjustment_basis_uses_future_actions") is False
        )
        if not certified or duplicate:
            close[:] = high[:] = low[:] = np.nan
        return close, high, low, duplicate

    def compute(self, universe: list[str], date: DateType, data_source) -> dict[str, float]:
        position = self.positions.get(date)
        if position is None:
            raise ValueError(f"No PIT minute partition for signal date {date}")
        if self.last_position is not None and position <= self.last_position:
            raise ValueError("R-10 dates must be evaluated in chronological order")
        start = max(0, position - 4) if self.last_position is None else self.last_position + 1
        scores: dict[str, float] = {}
        target = set(universe)
        for current_position in range(start, position + 1):
            trade_day = self.partition_dates[current_position]
            with self.partition_paths[current_position].open("rb") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    records = json.loads(line)
                    for symbol, record in records.items():
                        if len(symbol) != 6 or not symbol.isdigit():
                            continue
                        close, high, low, _ = self._parse(record, trade_day)
                        history = self.history.setdefault(symbol, deque(maxlen=3))
                        previous = self.last_seen.get(symbol)
                        if previous is not None and current_position - previous > 1:
                            history.clear()
                        if current_position == position and symbol in target and len(history) == 3:
                            close_history = np.concatenate([item[0] for item in history])[
                                -LONG_WINDOW:
                            ]
                            high_history = np.concatenate([item[1] for item in history])[
                                -LONG_WINDOW:
                            ]
                            low_history = np.concatenate([item[2] for item in history])[
                                -LONG_WINDOW:
                            ]
                            result = score_routes(
                                close_history, high_history, low_history, close, high, low
                            )[TREND_ROUTE]
                            if np.isfinite(result.score):
                                scores[symbol] = result.score
                        history.append((close, high, low))
                        self.last_seen[symbol] = current_position
        self.last_position = position
        return scores

    def preprocess(self, values: dict[str, float]) -> dict[str, float]:
        return {symbol: score for symbol, score in values.items() if np.isfinite(score)}


def create_factor(params: dict, name: str) -> Factor:
    minute_data_root = params.get("minute_data_root")
    if not isinstance(minute_data_root, str) or not minute_data_root.strip():
        raise ValueError("minute_data_root is required for R-10 trend band")
    return TrendBandFactor(minute_data_root, name)
