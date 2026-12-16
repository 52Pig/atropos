"""Abstract data source interface.

All data access goes through this abstraction so the engine can work
with CSV, HDF5, database, or API backends interchangeably.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date as DateType
from typing import Optional

from .schema import Bar


@dataclass
class DataSlice:
    """Result wrapper that guarantees aligned date indices across symbols."""

    bars: dict[str, list[Bar]]  # symbol -> list of Bar (sorted by date)
    start_date: DateType
    end_date: DateType
    symbols: list[str]


class DataSource(ABC):
    """Abstract data access layer for backtesting."""

    @abstractmethod
    def get_bar(self, symbol: str, d: DateType) -> Optional[Bar]:
        """Return a single bar, or None if no data (suspension/holiday)."""
        ...

    @abstractmethod
    def get_bars(self, symbols: list[str], start: DateType, end: DateType) -> dict[str, list[Bar]]:
        """Return bars for multiple symbols over a date range. Sorted ascending."""
        ...

    @abstractmethod
    def get_universe(self, d: DateType) -> list[str]:
        """Return the tradable universe for a given date.

        Excludes suspended stocks, and optionally ST stocks or stocks
        with insufficient history.
        """
        ...

    @abstractmethod
    def has_data(self, symbol: str, d: DateType) -> bool:
        """Check if symbol has data on a given date (not suspended)."""
        ...

    def get_fundamentals(
        self, symbols: list[str], d: DateType, fields: list[str]
    ) -> dict[str, dict[str, float]]:
        """Return fundamental data: {symbol: {field_name: value}}.

        Default returns empty dicts. Override in subclasses that support
        fundamental data.
        """
        return {s: {} for s in symbols}

    def get_sector(self, symbol: str, d: DateType) -> str:
        """Return sector classification. Default empty string."""
        return ""

    def get_is_st(self, symbol: str, d: DateType) -> bool:
        """Return whether a symbol was ST on ``d`` when metadata is available."""
        return False

    def get_is_suspended(self, symbol: str, d: DateType) -> bool:
        """Return point-in-time suspension status when metadata is available."""
        return False

    def get_listing_date(self, symbol: str) -> Optional[DateType]:
        """Return a known listing date, if the backend provides one."""
        return None

    def get_delisting_date(self, symbol: str) -> Optional[DateType]:
        """Return a known delisting date, if the backend provides one."""
        return None

    def get_corporate_actions(self, d: DateType) -> list:
        """Return point-in-time corporate actions effective on ``d``."""
        return []

    def get_trading_days(self, start: DateType, end: DateType) -> list[DateType]:
        """Return observed session dates in a range, when available.

        The default keeps compatibility with non-CSV backends; engines can fall
        back to their configured exchange calendar when a backend has no session
        index.
        """
        return []

    def get_close_price(self, symbol: str, d: DateType) -> Optional[float]:
        """Convenience: return close price for a symbol on a date."""
        bar = self.get_bar(symbol, d)
        return bar.close if bar else None

    def preload(self, symbols: list[str], start: DateType, end: DateType) -> None:
        """Pre-load data into cache. Subclasses may override for performance."""
        self.get_bars(symbols, start, end)

    def get_close_prices_batch(self, symbols: list[str], d: DateType) -> dict[str, float]:
        """Batch-get close prices for multiple symbols on a single date.

        Default implementation loops over get_close_price().
        Subclasses may override with more efficient implementations
        (e.g., reading a single row per CSV file).

        Returns:
            {symbol: close_price}, only includes symbols with valid data.
        """
        result = {}
        for sym in symbols:
            price = self.get_close_price(sym, d)
            if price is not None:
                result[sym] = price
        return result
