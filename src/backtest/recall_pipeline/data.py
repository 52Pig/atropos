"""Memory-mapped market-data panel for repeatable factor calculations."""

from __future__ import annotations

import json
import logging
import math
import os
from bisect import bisect_left, bisect_right
from datetime import date, timedelta
from pathlib import Path
from typing import Optional, Union

import numpy as np

from market_data.schema import Bar
from market_data.source import DataSource
from .storage import sha256_file

logger = logging.getLogger(__name__)
PANEL_FIELDS = 8


class MemoryDataSource(DataSource):
    """Date/symbol indexed memory-mapped panel with lazy Bar materialization."""

    def __init__(
        self,
        source: DataSource,
        symbols: list[str],
        dates: list[date],
        panel,
        minimum_listing_sessions: int = 0,
    ):
        self._source = source
        self.symbols = symbols
        self.dates = dates
        self._panel = panel
        self._symbol_index = {symbol: index for index, symbol in enumerate(symbols)}
        self._date_index = {day: index for index, day in enumerate(dates)}
        self._minimum_listing_sessions = minimum_listing_sessions
        self._first_session = {}
        for symbol_index, symbol in enumerate(symbols):
            present = np.flatnonzero(np.isfinite(panel[:, symbol_index, 0]))
            if len(present):
                self._first_session[symbol] = int(present[0])
        self._universe_by_date = {
            day: self._build_daily_universe(source, day, index) for index, day in enumerate(dates)
        }

    def _build_daily_universe(self, source, day: date, date_index: int) -> list[str]:
        has_csv_index = hasattr(source, "_file_map")
        if has_csv_index:
            candidates = [
                symbol
                for symbol_index, symbol in enumerate(self.symbols)
                if math.isfinite(float(self._panel[date_index, symbol_index, 0]))
            ]
        else:
            candidates = source.get_universe(day)
        excluded = getattr(source, "_exclusions", set())
        exclude_st = bool(getattr(source, "_exclude_st", False))
        exclude_suspended = bool(getattr(source, "_exclude_suspended", False))
        result = []
        for symbol in candidates:
            symbol_index = self._symbol_index.get(symbol)
            if symbol_index is None:
                continue
            if not math.isfinite(float(self._panel[date_index, symbol_index, 0])):
                continue
            if (
                date_index - self._first_session.get(symbol, date_index)
                < self._minimum_listing_sessions
            ):
                continue
            clean_symbol = (
                source._clean_symbol(symbol) if hasattr(source, "_clean_symbol") else symbol
            )
            if (clean_symbol, day) in excluded:
                continue
            listing_date = source.get_listing_date(symbol)
            delisting_date = source.get_delisting_date(symbol)
            if listing_date is not None and day < listing_date:
                continue
            if delisting_date is not None and day > delisting_date:
                continue
            if exclude_st and source.get_is_st(symbol, day):
                continue
            volume = float(self._panel[date_index, symbol_index, 4])
            if exclude_suspended and (volume <= 0 or source.get_is_suspended(symbol, day)):
                continue
            result.append(symbol)
        return sorted(result)

    def _bar_at(self, date_index: int, symbol_index: int) -> Optional[Bar]:
        values = self._panel[date_index, symbol_index]
        if not math.isfinite(float(values[0])):
            return None
        symbol = self.symbols[symbol_index]
        day = self.dates[date_index]
        return Bar(
            symbol=symbol,
            date=day,
            open=float(values[0]),
            high=float(values[1]),
            low=float(values[2]),
            close=float(values[3]),
            volume=int(values[4]),
            amount=float(values[5]),
            adj_factor=float(values[6]),
            price_mode=getattr(self._source, "_price_adjustment", "raw"),
            prev_close=(float(values[7]) if math.isfinite(float(values[7])) else None),
        )

    def get_bar(self, symbol: str, day: date) -> Optional[Bar]:
        date_index = self._date_index.get(day)
        symbol_index = self._symbol_index.get(symbol)
        if date_index is None or symbol_index is None:
            return None
        return self._bar_at(date_index, symbol_index)

    def get_bars(self, symbols: list[str], start: date, end: date) -> dict[str, list[Bar]]:
        first = bisect_left(self.dates, start)
        last = bisect_right(self.dates, end)
        result = {}
        for symbol in symbols:
            symbol_index = self._symbol_index.get(symbol)
            if symbol_index is None:
                continue
            bars = []
            for date_index in range(first, last):
                bar = self._bar_at(date_index, symbol_index)
                if bar is not None:
                    bars.append(bar)
            if bars:
                result[symbol] = bars
        return result

    def get_universe(self, day: date) -> list[str]:
        return list(self._universe_by_date.get(day, []))

    def has_data(self, symbol: str, day: date) -> bool:
        return self.get_bar(symbol, day) is not None

    def get_fundamentals(self, symbols, day, fields):
        return self._source.get_fundamentals(symbols, day, fields)

    def get_sector(self, symbol: str, day: date) -> str:
        return self._source.get_sector(symbol, day)

    def get_is_st(self, symbol: str, day: date) -> bool:
        return self._source.get_is_st(symbol, day)

    def get_is_suspended(self, symbol: str, day: date) -> bool:
        return not self.has_data(symbol, day) or self._source.get_is_suspended(symbol, day)

    def get_listing_date(self, symbol: str):
        return self._source.get_listing_date(symbol)

    def get_delisting_date(self, symbol: str):
        return self._source.get_delisting_date(symbol)

    def get_corporate_actions(self, day: date) -> list:
        return self._source.get_corporate_actions(day)

    def get_trading_days(self, start: date, end: date) -> list[date]:
        first = bisect_left(self.dates, start)
        last = bisect_right(self.dates, end)
        return self.dates[first:last]

    def get_close_prices_batch(self, symbols: list[str], day: date) -> dict[str, float]:
        date_index = self._date_index.get(day)
        if date_index is None:
            return {}
        result = {}
        for symbol in symbols:
            symbol_index = self._symbol_index.get(symbol)
            if symbol_index is None:
                continue
            close = float(self._panel[date_index, symbol_index, 3])
            if math.isfinite(close):
                result[symbol] = close
        return result

    def get_adjusted_close_prices_batch(self, symbols: list[str], day: date) -> dict[str, float]:
        date_index = self._date_index.get(day)
        if date_index is None:
            return {}
        result = {}
        price_adjustment = getattr(self._source, "_price_adjustment", "raw")
        for symbol in symbols:
            symbol_index = self._symbol_index.get(symbol)
            if symbol_index is None:
                continue
            close = float(self._panel[date_index, symbol_index, 3])
            factor = float(self._panel[date_index, symbol_index, 6])
            if not math.isfinite(close) or close <= 0:
                continue
            result[symbol] = close if price_adjustment == "adjusted" else close * factor
        return result

    def available_symbols(self) -> list[str]:
        return list(self.symbols)


def load_memory_data_source(
    source,
    start: date,
    end: date,
    warmup_calendar_days: int,
    universe: Optional[list[str]] = None,
    cache_root: Optional[Union[str, Path]] = None,
    data_fingerprint: Optional[str] = None,
    minimum_listing_sessions: int = 0,
):
    """Load or reuse a checksummed, memory-mapped panel covering factor warmup."""
    history_start = start - timedelta(days=warmup_calendar_days)
    symbols = source.available_symbols()
    configured_symbols = set(universe) if universe is not None else None
    if configured_symbols is not None:
        symbols = [symbol for symbol in symbols if symbol in configured_symbols]
    if not symbols:
        raise ValueError("No market-data symbols are available for the pipeline")

    trading_days = source.get_trading_days(history_start, end)
    if not trading_days:
        raise ValueError("No trading sessions overlap the requested period and warmup")
    dates = sorted(set(trading_days))
    symbols = sorted(symbols)
    shape = (len(dates), len(symbols), PANEL_FIELDS)

    panel_path = Path(cache_root).resolve() / "market_panel.npy" if cache_root else None
    metadata_path = panel_path.with_suffix(".json") if panel_path else None
    expected = {
        "data_fingerprint": data_fingerprint,
        "start_date": dates[0].isoformat(),
        "end_date": dates[-1].isoformat(),
        "symbols": symbols,
        "sessions": len(dates),
        "shape": list(shape),
        "minimum_listing_sessions": minimum_listing_sessions,
    }
    if panel_path and metadata_path and panel_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        recorded_checksum = metadata.pop("panel_sha256", None)
        if metadata == expected and recorded_checksum == sha256_file(panel_path):
            panel = np.load(panel_path, mmap_mode="r", allow_pickle=False)
            if panel.shape == shape:
                logger.info("Loaded cached factor market panel from %s", panel_path)
                return (
                    MemoryDataSource(
                        source,
                        symbols,
                        dates,
                        panel,
                        minimum_listing_sessions,
                    ),
                    dates,
                )

    if panel_path is None or metadata_path is None:
        raise ValueError("cache_root is required for the reproducible market panel")
    panel_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = panel_path.with_name(f".{panel_path.stem}.building.npy")
    if temporary_path.exists():
        temporary_path.unlink()
    panel = np.lib.format.open_memmap(temporary_path, mode="w+", dtype=np.float64, shape=shape)
    panel[:] = np.nan

    for symbol_index, symbol in enumerate(symbols, start=1):
        bars = source.get_bars([symbol], dates[0], dates[-1]).get(symbol, [])
        for bar in bars:
            date_index = bisect_left(dates, bar.date)
            if date_index >= len(dates) or dates[date_index] != bar.date:
                continue
            panel[date_index, symbol_index - 1] = (
                bar.open,
                bar.high,
                bar.low,
                bar.close,
                bar.volume,
                bar.amount,
                bar.adj_factor,
                bar.prev_close if bar.prev_close is not None else np.nan,
            )
        if symbol_index % 1000 == 0 or symbol_index == len(symbols):
            logger.info("Built factor market panel for %d/%d symbols", symbol_index, len(symbols))
    panel.flush()
    del panel
    os.replace(temporary_path, panel_path)
    metadata = {**expected, "panel_sha256": sha256_file(panel_path)}
    temporary_metadata_path = metadata_path.with_name(f".{metadata_path.name}.tmp")
    temporary_metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(temporary_metadata_path, metadata_path)
    mapped = np.load(panel_path, mmap_mode="r", allow_pickle=False)
    return (
        MemoryDataSource(
            source,
            symbols,
            dates,
            mapped,
            minimum_listing_sessions,
        ),
        dates,
    )
