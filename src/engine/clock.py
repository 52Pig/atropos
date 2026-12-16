"""Simulation clock that iterates over trading days.

For daily backtesting, each tick is one trading day.
Extensible to intraday via the Frequency enum.
"""

from datetime import date as DateType
from enum import Enum
from typing import Generator, Optional

from utils.calendar import AShareCalendar


class Frequency(Enum):
    """Bar frequency for the simulation clock."""

    DAILY = "daily"
    H1 = "1h"
    M30 = "30m"
    M5 = "5m"
    TICK = "tick"


class SimulationClock:
    """Iterates over trading days within a backtest date range.

    At each tick, the clock provides the current simulation date and
    can peek at the next date for fill logic (e.g., fill at next bar's open).
    """

    def __init__(
        self,
        start: DateType,
        end: DateType,
        calendar: Optional[AShareCalendar] = None,
        frequency: Frequency = Frequency.DAILY,
        trading_days: Optional[list[DateType]] = None,
    ):
        self._start = start
        self._end = end
        self._calendar = calendar or AShareCalendar()
        self._frequency = frequency
        observed = [d for d in (trading_days or []) if start <= d <= end]
        self._trading_days = (
            sorted(set(observed)) if observed else list(self._calendar.trading_days(start, end))
        )
        self._index = 0

    @property
    def frequency(self) -> Frequency:
        return self._frequency

    @property
    def start_date(self) -> DateType:
        return self._start

    @property
    def end_date(self) -> DateType:
        return self._end

    @property
    def current_date(self) -> Optional[DateType]:
        if 0 <= self._index < len(self._trading_days):
            return self._trading_days[self._index]
        return None

    def peek_next(self) -> Optional[DateType]:
        """Return the next trading day without advancing."""
        if self._index + 1 < len(self._trading_days):
            return self._trading_days[self._index + 1]
        return None

    def peek_prev(self) -> Optional[DateType]:
        """Return the previous trading day without rewinding."""
        if self._index > 0:
            return self._trading_days[self._index - 1]
        return None

    def advance(self) -> bool:
        """Advance to the next trading day. Returns True if advanced, False if exhausted."""
        self._index += 1
        return self._index < len(self._trading_days)

    def __iter__(self) -> Generator[DateType, None, None]:
        self._index = 0
        while self._index < len(self._trading_days):
            yield self._trading_days[self._index]
            self._index += 1

    def reset(self) -> None:
        self._index = 0

    def progress(self) -> float:
        if not self._trading_days:
            return 0.0
        return self._index / len(self._trading_days)

    def total_days(self) -> int:
        return len(self._trading_days)

    def days_remaining(self) -> int:
        return max(0, len(self._trading_days) - self._index)
