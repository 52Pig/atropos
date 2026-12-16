"""A-share trading calendar.

Generates a default Mon-Fri calendar and overlays known holidays.
For production use, supply a CSV of actual trading days.
"""

from datetime import date, timedelta
from typing import Generator, Optional


class AShareCalendar:
    """Trading calendar for Shanghai/Shenzhen exchanges."""

    def __init__(self, holiday_csv: Optional[str] = None):
        self._holidays: set[date] = set()
        self._trading_days: list[date] = []
        self._trading_set: set[date] = set()
        self._built = False
        if holiday_csv:
            self._load_holidays(holiday_csv)

    def _load_holidays(self, path: str) -> None:
        import csv

        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                d = date.fromisoformat(row["date"])
                self._holidays.add(d)

    def is_trading_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self._holidays

    def next_trading_day(self, d: date, offset: int = 1) -> date:
        step = 1 if offset > 0 else -1
        count = 0
        current = d
        while count < abs(offset):
            current += timedelta(days=step)
            if self.is_trading_day(current):
                count += 1
        return current

    def prev_trading_day(self, d: date, offset: int = 1) -> date:
        return self.next_trading_day(d, -offset)

    def trading_days(self, start: date, end: date) -> Generator[date, None, None]:
        current = start
        while current <= end:
            if self.is_trading_day(current):
                yield current
            current += timedelta(days=1)

    def trading_days_list(self, start: date, end: date) -> list[date]:
        return list(self.trading_days(start, end))

    def is_month_end(self, d: date) -> bool:
        next_day = d + timedelta(days=1)
        return next_day.month != d.month

    def is_quarter_end(self, d: date) -> bool:
        next_day = d + timedelta(days=1)
        return next_day.month != d.month and d.month in (3, 6, 9, 12)

    def days_between(self, start: date, end: date) -> int:
        return sum(1 for _ in self.trading_days(start, end))

    def add_default_holidays(self, holidays: list[date]) -> None:
        for d in holidays:
            self._holidays.add(d)
