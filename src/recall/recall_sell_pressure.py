"""Point-in-time intraday features and gate logic for sell-pressure routes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable


EARLY_START = "0931"
EARLY_END = "1025"
TAIL_START = "1401"
TAIL_END = "1455"
MID_WINDOWS = (("1026", "1130"), ("1301", "1400"))
LIMIT_DOWN_WINDOW = ("1451", "1456")
Q_MAX_OBSERVATIONS = 54
DEFAULT_MIN_VALID_Q_RETURNS = 40


@dataclass(frozen=True)
class WindowMetrics:
    complete: bool
    amount: float | None
    q: float | None
    valid_returns: int


@dataclass(frozen=True)
class DayMetrics:
    early_return: float | None
    early: WindowMetrics
    tail: WindowMetrics
    mid_complete: bool
    mid_continuation_return: float | None
    tail_return: float | None
    close_position: float | None
    limit_down: bool | None
    limit_down_amount: float | None


def _expected_minutes(start: str, end: str) -> list[str]:
    start_time = datetime.strptime(start, "%H%M")
    end_time = datetime.strptime(end, "%H%M")
    result = []
    current = start_time
    while current <= end_time:
        result.append(current.strftime("%H%M"))
        current += timedelta(minutes=1)
    return result


def _slot_map(rows: Iterable[list]) -> dict[str, list]:
    slots: dict[str, list] = {}
    for row in rows:
        if not row or len(row) < 7:
            continue
        stamp = str(row[0])
        if len(stamp) != 14 or not stamp.isdigit():
            continue
        minute = stamp[8:12]
        if minute in slots:
            raise ValueError(f"Duplicate PIT minute bar at {stamp}")
        slots[minute] = row
    return slots


def _window_metrics(
    slots: dict[str, list], start: str, end: str, minimum_q_returns: int
) -> WindowMetrics:
    minutes = _expected_minutes(start, end)
    if any(minute not in slots for minute in minutes):
        return WindowMetrics(False, None, None, 0)

    amounts: list[float] = []
    weighted_down_moves = 0.0
    eligible_amount = 0.0
    valid_returns = 0
    for index, minute in enumerate(minutes):
        row = slots[minute]
        amount = float(row[6])
        if not math.isfinite(amount) or amount < 0:
            return WindowMetrics(False, None, None, 0)
        amounts.append(amount)
        if index == 0 or amount == 0:
            continue
        previous = float(slots[minutes[index - 1]][2])
        close = float(row[2])
        if not math.isfinite(previous) or not math.isfinite(close) or previous <= 0 or close <= 0:
            continue
        minute_return = close / previous - 1.0
        weighted_down_moves += amount * max(-minute_return, 0.0)
        eligible_amount += amount
        valid_returns += 1

    total_amount = sum(amounts)
    q_value = (
        weighted_down_moves / eligible_amount
        if valid_returns >= minimum_q_returns and eligible_amount > 0
        else None
    )
    return WindowMetrics(True, total_amount, q_value, valid_returns)


def _minute_return(slots: dict[str, list], first: str, last: str) -> float | None:
    first_row, last_row = slots.get(first), slots.get(last)
    if first_row is None or last_row is None:
        return None
    first_close, last_close = float(first_row[2]), float(last_row[2])
    if not all(math.isfinite(value) and value > 0 for value in (first_close, last_close)):
        return None
    return last_close / first_close - 1.0


def build_day_metrics(
    minute_rows: Iterable[list],
    *,
    official_high: float,
    official_low: float,
    official_close: float,
    lower_limit: float | None,
    minimum_q_returns: int = DEFAULT_MIN_VALID_Q_RETURNS,
) -> DayMetrics:
    """Build signal-day features using only that day's bars and supplied T-day facts."""
    if not 1 <= minimum_q_returns <= Q_MAX_OBSERVATIONS:
        raise ValueError(f"minimum_q_returns must be in [1, {Q_MAX_OBSERVATIONS}]")
    slots = _slot_map(minute_rows)
    early = _window_metrics(slots, EARLY_START, EARLY_END, minimum_q_returns)
    tail = _window_metrics(slots, TAIL_START, TAIL_END, minimum_q_returns)
    early_return = _minute_return(slots, EARLY_START, EARLY_END)
    tail_return = _minute_return(slots, TAIL_START, TAIL_END)

    mid_minutes = [minute for start, end in MID_WINDOWS for minute in _expected_minutes(start, end)]
    mid_complete = all(minute in slots for minute in mid_minutes)
    mid_continuation = None
    if mid_complete:
        early_close = float(slots[EARLY_END][2]) if EARLY_END in slots else math.nan
        mid_low = min(float(slots[minute][4]) for minute in mid_minutes)
        if math.isfinite(early_close) and early_close > 0 and math.isfinite(mid_low):
            mid_continuation = mid_low / early_close - 1.0

    close_position = None
    if all(math.isfinite(value) for value in (official_high, official_low, official_close)):
        spread = official_high - official_low
        if spread > 0:
            close_position = (official_close - official_low) / spread

    limit_minutes = _expected_minutes(*LIMIT_DOWN_WINDOW)
    limit_amount = None
    limit_down = None
    if lower_limit is not None and math.isfinite(lower_limit) and lower_limit > 0:
        if all(minute in slots for minute in limit_minutes):
            limit_down_amount = sum(float(slots[minute][6]) for minute in limit_minutes)
            limit_amount = limit_down_amount
            limit_down = all(
                all(
                    math.isfinite(float(slots[minute][field]))
                    and round(float(slots[minute][field]) * 100) == round(lower_limit * 100)
                    for field in (2, 3, 4)
                )
                for minute in limit_minutes
            )

    return DayMetrics(
        early_return=early_return,
        early=early,
        tail=tail,
        mid_complete=mid_complete,
        mid_continuation_return=mid_continuation,
        tail_return=tail_return,
        close_position=close_position,
        limit_down=limit_down,
        limit_down_amount=limit_amount,
    )


def historical_baselines(history: list[dict], minimum_history: int = 15) -> dict | None:
    """Calculate fixed T-20..T-1 medians. The caller passes only prior sessions."""
    if len(history) != 20:
        return None
    keys = ("q_early", "q_tail", "amount_early", "amount_tail")
    result = {}
    for key in keys:
        values = [float(row[key]) for row in history if row.get(key) is not None]
        if len(values) < minimum_history or not all(math.isfinite(value) for value in values):
            return None
        ordered = sorted(values)
        baseline = ordered[len(values) // 2]
        if len(values) % 2 == 0:
            baseline = (baseline + ordered[len(values) // 2 - 1]) / 2
        if baseline <= 0:
            continue
        result[key] = baseline
    return result


def compute_stages(day: DayMetrics, baselines: dict | None, is_eligible: bool) -> dict[str, dict]:
    """Return ordered, cumulative gate states for both route hypotheses."""
    early_drop = day.early_return is not None and day.early_return <= -0.005
    valid_q = day.early.q is not None and day.tail.q is not None
    g0 = is_eligible and early_drop
    g1 = g0 and valid_q and day.early.q > 0

    features = {}
    q_history_valid = baselines and "q_early" in baselines and "q_tail" in baselines
    if q_history_valid and g1:
        e = day.early.q / baselines["q_early"]
        tail_pressure = day.tail.q / baselines["q_tail"]
        d = 1.0 - tail_pressure / e if e > 0 else math.nan
        if all(math.isfinite(value) for value in (e, tail_pressure, d)):
            features.update({"E": e, "L": tail_pressure, "D": d})

    activity_history_valid = (
        baselines
        and "amount_early" in baselines
        and "amount_tail" in baselines
        and day.early.amount is not None
        and day.tail.amount is not None
    )
    if activity_history_valid:
        a_early = day.early.amount / baselines["amount_early"]
        a_tail = day.tail.amount / baselines["amount_tail"]
        v = a_tail / a_early if a_early > 0 else math.nan
        if all(math.isfinite(value) for value in (a_early, a_tail, v)):
            features.update({"A_early": a_early, "A_tail": a_tail, "V": v})

    g2 = g1 and "D" in features
    g3 = g2 and features["E"] >= 1.5
    g4 = g3 and features["L"] < 1 and features["D"] > 0
    g5 = (
        g4
        and day.mid_complete
        and day.mid_continuation_return is not None
        and day.mid_continuation_return >= -0.02
    )
    g6 = g5 and day.tail_return is not None and day.tail_return >= -0.003
    g7 = g6 and day.close_position is not None and day.close_position >= 0.2
    g8 = g7 and day.limit_down is False
    common = [g0, g1, g2, g3, g4, g5, g6, g7, g8]

    stages = {}
    for index, eligible in enumerate(common):
        score = None
        if eligible:
            if index == 0:
                score = -day.early_return
            elif index == 1:
                score = 1.0 - day.tail.q / day.early.q
            else:
                score = features["D"]
        stages[f"G{index}"] = {"eligible": bool(eligible), "score": score}

    activity_valid = all(key in features for key in ("A_early", "A_tail", "V"))
    decay_g9 = g8 and activity_valid and 0.5 <= features["A_tail"] < 1
    decay_g10 = decay_g9 and features["V"] < 1
    decay = [decay_g9, decay_g10, decay_g10]
    decay_score = features.get("D")
    decay_rank_score = (
        decay_score * max(-math.log(features["A_tail"]), 0.0)
        if decay_score is not None and "A_tail" in features
        else None
    )
    decay_scores = [decay_score, decay_score, decay_rank_score]
    for offset, (eligible, score) in enumerate(zip(decay, decay_scores), start=9):
        stages[f"decay_G{offset}"] = {
            "eligible": bool(eligible),
            "score": score if eligible else None,
        }

    absorption_g9 = g8 and activity_valid and features["A_tail"] > 1
    absorption_score = features["D"] * math.log(features["A_tail"]) if absorption_g9 else None
    stages["absorption_G9"] = {
        "eligible": bool(absorption_g9),
        "score": features["D"] if absorption_g9 else None,
    }
    stages["absorption_G10_V_lt_1"] = {
        "eligible": bool(absorption_g9 and features["V"] < 1),
        "score": features["D"] if absorption_g9 and features["V"] < 1 else None,
    }
    stages["absorption_G10_V_ge_1"] = {
        "eligible": bool(absorption_g9 and features["V"] >= 1),
        "score": features["D"] if absorption_g9 and features["V"] >= 1 else None,
    }
    stages["absorption_G11"] = {
        "eligible": bool(absorption_g9),
        "score": absorption_score,
    }
    return {"stages": stages, "features": features}
