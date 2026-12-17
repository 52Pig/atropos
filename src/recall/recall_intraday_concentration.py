"""PIT intraday amount-concentration features for recall research."""

from __future__ import annotations

import math
from statistics import median
from typing import Iterable


CONTINUOUS_SESSIONS = (("0931", "1130"), ("1301", "1456"))
HISTORY_SESSIONS = 20
AMOUNT_INDEX = 6


def _minute_slots(start: str, end: str) -> tuple[str, ...]:
    start_hour, start_minute = (int(value) for value in (start[:2], start[2:]))
    end_hour, end_minute = (int(value) for value in (end[:2], end[2:]))
    current = start_hour * 60 + start_minute
    stop = end_hour * 60 + end_minute
    slots = []
    while current <= stop:
        slots.append(f"{current // 60:02d}{current % 60:02d}")
        current += 1
    return tuple(slots)


EXPECTED_SESSIONS = tuple(_minute_slots(start, end) for start, end in CONTINUOUS_SESSIONS)
EXPECTED_SLOTS = tuple(slot for session in EXPECTED_SESSIONS for slot in session)
EXPECTED_SLOT_SET = frozenset(EXPECTED_SLOTS)


def compute_amount_concentration(
    minute_rows: Iterable[list], *, signal_date: str
) -> tuple[dict[str, float | str] | None, str | None]:
    """Measure amount concentration across the 236 continuous-session minutes."""
    amounts_by_minute: dict[str, float] = {}
    full_day_amounts = []

    for row in minute_rows:
        if len(row) <= AMOUNT_INDEX:
            return None, "minute_row_missing_amount"

        stamp = str(row[0])
        if len(stamp) != 14 or not stamp.isdigit() or stamp[:8] != signal_date:
            return None, "invalid_minute_timestamp"
        if stamp[12:14] != "00":
            return None, "invalid_minute_seconds"

        try:
            amount = float(row[AMOUNT_INDEX])
        except (TypeError, ValueError):
            return None, "invalid_minute_amount"
        if not math.isfinite(amount) or amount < 0:
            return None, "invalid_minute_amount"
        full_day_amounts.append(amount)

        minute = stamp[8:12]
        if minute not in EXPECTED_SLOT_SET:
            continue
        if minute in amounts_by_minute:
            return None, "duplicate_continuous_minute"
        amounts_by_minute[minute] = amount

    if len(full_day_amounts) != 240:
        return None, "unexpected_daily_minute_count"
    if len(amounts_by_minute) != len(EXPECTED_SLOTS):
        return None, "incomplete_continuous_minutes"

    total_amount = math.fsum(amounts_by_minute.values())
    full_day_amount = math.fsum(full_day_amounts)
    if total_amount <= 0 or full_day_amount <= 0:
        return None, "zero_daily_amount"

    shares = [amounts_by_minute[minute] / total_amount for minute in EXPECTED_SLOTS]
    hhi = math.fsum(share * share for share in shares)
    ordered_shares = sorted(shares, reverse=True)
    peak_minute = min(
        minute
        for minute, amount in amounts_by_minute.items()
        if amount == max(amounts_by_minute.values())
    )
    return (
        {
            "hhi": hhi,
            "effective_minutes": 1.0 / hhi,
            "total_amount": total_amount,
            "full_day_amount": full_day_amount,
            "positive_amount_minutes": float(
                sum(amount > 0 for amount in amounts_by_minute.values())
            ),
            "peak_minute": peak_minute,
            "peak_minute_share": ordered_shares[0],
            "top_five_minute_share": math.fsum(ordered_shares[:5]),
            "closing_period_peak": float(peak_minute >= "1401"),
        },
        None,
    )


def concentration_shift_score(current_hhi: float, prior_hhi: Iterable[float]) -> float | None:
    """Return log HHI relative to the median of the previous 20 sessions."""
    history = list(prior_hhi)
    if len(history) != HISTORY_SESSIONS:
        return None
    if not math.isfinite(current_hhi) or current_hhi <= 0:
        return None
    if any(not math.isfinite(value) or value <= 0 for value in history):
        return None
    baseline = median(history)
    if baseline <= 0:
        return None
    return math.log(current_hhi / baseline)
