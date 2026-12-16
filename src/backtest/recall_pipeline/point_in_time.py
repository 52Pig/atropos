"""A data-source view that rejects requests later than a factor's signal date."""

from __future__ import annotations

from datetime import date

from market_data.source import DataSource


class PointInTimeDataSource(DataSource):
    """Expose only data available on or before one after-close signal date."""

    def __init__(self, source: DataSource, as_of: date):
        self._source = source
        self.as_of = as_of

    def _check_date(self, requested: date, operation: str) -> None:
        if requested > self.as_of:
            raise ValueError(
                f"{operation} requested {requested} after the signal date {self.as_of}"
            )

    def get_bar(self, symbol: str, day: date):
        self._check_date(day, "get_bar")
        return self._source.get_bar(symbol, day)

    def get_bars(self, symbols: list[str], start: date, end: date):
        self._check_date(end, "get_bars end")
        if start > self.as_of:
            raise ValueError(f"get_bars start {start} is after the signal date {self.as_of}")
        return self._source.get_bars(symbols, start, end)

    def get_universe(self, day: date) -> list[str]:
        self._check_date(day, "get_universe")
        return self._source.get_universe(day)

    def has_data(self, symbol: str, day: date) -> bool:
        self._check_date(day, "has_data")
        return self._source.has_data(symbol, day)

    def get_fundamentals(self, symbols, day, fields):
        self._check_date(day, "get_fundamentals")
        return self._source.get_fundamentals(symbols, day, fields)

    def get_sector(self, symbol: str, day: date) -> str:
        self._check_date(day, "get_sector")
        return self._source.get_sector(symbol, day)

    def get_is_st(self, symbol: str, day: date) -> bool:
        self._check_date(day, "get_is_st")
        return self._source.get_is_st(symbol, day)

    def get_is_suspended(self, symbol: str, day: date) -> bool:
        self._check_date(day, "get_is_suspended")
        return self._source.get_is_suspended(symbol, day)

    def get_listing_date(self, symbol: str):
        listing_date = self._source.get_listing_date(symbol)
        return listing_date if listing_date is None or listing_date <= self.as_of else None

    def get_delisting_date(self, symbol: str):
        delisting_date = self._source.get_delisting_date(symbol)
        return delisting_date if delisting_date is None or delisting_date <= self.as_of else None

    def get_corporate_actions(self, day: date) -> list:
        self._check_date(day, "get_corporate_actions")
        return self._source.get_corporate_actions(day)

    def get_trading_days(self, start: date, end: date) -> list[date]:
        self._check_date(end, "get_trading_days end")
        if start > self.as_of:
            raise ValueError(
                f"get_trading_days start {start} is after the signal date {self.as_of}"
            )
        return self._source.get_trading_days(start, end)

    def get_close_price(self, symbol: str, day: date):
        bar = self.get_bar(symbol, day)
        return bar.close if bar else None

    def get_close_prices_batch(self, symbols: list[str], day: date) -> dict[str, float]:
        self._check_date(day, "get_close_prices_batch")
        return self._source.get_close_prices_batch(symbols, day)

    def get_adjusted_close_prices_batch(self, symbols: list[str], day: date) -> dict[str, float]:
        self._check_date(day, "get_adjusted_close_prices_batch")
        if hasattr(self._source, "get_adjusted_close_prices_batch"):
            return self._source.get_adjusted_close_prices_batch(symbols, day)
        result = {}
        for symbol in symbols:
            bar = self._source.get_bar(symbol, day)
            if bar is not None:
                result[symbol] = bar.adjusted_close()
        return result

    def available_symbols(self) -> list[str]:
        return self.get_universe(self.as_of)

    def preload(self, symbols: list[str], start: date, end: date) -> None:
        self._check_date(end, "preload end")
        if start > self.as_of:
            raise ValueError(f"preload start {start} is after the signal date {self.as_of}")
        self._source.preload(symbols, start, end)
