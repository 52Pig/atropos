"""Point-in-time intraday realized-volatility features."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Iterable


CONTINUOUS_SESSIONS = (("0931", "1130"), ("1301", "1456"))
EARLY_DECLINE_START = "0931"
EARLY_DECLINE_END = "1025"


def _expected_minutes(start: str, end: str) -> list[str]:
    current = datetime.strptime(start, "%H%M")
    end_time = datetime.strptime(end, "%H%M")
    minutes = []
    while current <= end_time:
        minutes.append(current.strftime("%H%M"))
        current += timedelta(minutes=1)
    return minutes


def compute_intraday_volatility_features(
    minute_rows: Iterable[list], *, signal_date: str
) -> dict | None:
    """Calculate four close-based features from complete T-day continuous sessions."""
    expected_by_session = [_expected_minutes(start, end) for start, end in CONTINUOUS_SESSIONS]
    expected = {minute for session in expected_by_session for minute in session}
    close_by_minute = {}
    for row in minute_rows:
        if not row or len(row) < 3:
            continue
        stamp = str(row[0])
        if (
            len(stamp) != 14
            or not stamp.isdigit()
            or stamp[:8] != signal_date
            or stamp[12:14] != "00"
        ):
            continue
        minute = stamp[8:12]
        if minute not in expected:
            continue
        if minute in close_by_minute:
            raise ValueError(f"Duplicate PIT minute bar at {stamp}")
        close = float(row[2])
        if not math.isfinite(close) or close <= 0:
            return None
        close_by_minute[minute] = close

    if expected.difference(close_by_minute):
        return None

    returns = []
    for session in expected_by_session:
        returns.extend(
            close_by_minute[minute] / close_by_minute[previous] - 1.0
            for previous, minute in zip(session, session[1:])
        )
    upside_variance = sum(value * value for value in returns if value > 0)
    downside_variance = sum(value * value for value in returns if value < 0)
    early_return = close_by_minute[EARLY_DECLINE_END] / close_by_minute[EARLY_DECLINE_START] - 1.0
    return {
        "intraday_upside_volatility": math.sqrt(upside_variance),
        "intraday_downside_volatility": math.sqrt(downside_variance),
        "intraday_total_volatility": math.sqrt(upside_variance + downside_variance),
        "intraday_early_decline": -early_return,
        "early_return": early_return,
    }
