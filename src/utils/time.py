"""Date arithmetic utilities for backtesting."""

from datetime import date, timedelta
from typing import Generator


def date_range(start: date, end: date) -> Generator[date, None, None]:
    """Yield all dates from start to end inclusive."""
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def next_day(d: date, offset: int = 1) -> date:
    return d + timedelta(days=offset)


def prev_day(d: date, offset: int = 1) -> date:
    return d - timedelta(days=offset)


def next_trading_day(d: date, calendar=None, offset: int = 1) -> date:
    """Delegates to calendar if provided, otherwise returns next weekday."""
    if calendar is not None:
        return calendar.next_trading_day(d, offset)
    step = 1 if offset > 0 else -1
    count = 0
    current = d
    while count < abs(offset):
        current += timedelta(days=step)
        if current.weekday() < 5:
            count += 1
    return current


def prev_trading_day(d: date, calendar=None, offset: int = 1) -> date:
    return next_trading_day(d, calendar, -offset)


def days_between(start: date, end: date) -> int:
    return (end - start).days


def is_month_end(d: date) -> bool:
    return (d + timedelta(days=1)).month != d.month


def is_quarter_end(d: date) -> bool:
    return is_month_end(d) and d.month in (3, 6, 9, 12)
