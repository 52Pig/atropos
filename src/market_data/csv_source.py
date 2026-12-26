"""CSV-based data source for daily OHLCV bars.

Reads from a directory structure like:
    data_root/
      000001.csv
      000002.csv
      ...

Each CSV has columns: date,open,high,low,close,volume,amount,adj_factor
All values use forward-adjusted prices (复权).

Memory optimization: Uses lightweight date→row_number index (~10MB for 5000 stocks)
instead of loading all Bar objects into memory. Bar data is read on-demand from CSV
with a small LRU DataFrame cache for frequently accessed symbols.
"""

import csv
import gzip
import json
import logging
import math
import threading
from bisect import bisect_left
from collections import OrderedDict
from datetime import date as DateType
from pathlib import Path
from typing import Optional

import pandas as pd

from .schema import Bar, CorporateAction
from .source import DataSource

logger = logging.getLogger(__name__)


class CsvDataSource(DataSource):
    """Reads daily OHLCV bars from CSV files on disk with streaming access.

    Uses a lightweight date→row_number index per symbol (built lazily by reading
    only the date column) and a small LRU cache of full DataFrames (default 50)
    for frequently accessed symbols.

    Args:
        data_root: directory containing per-stock CSV files
        encoding: CSV file encoding
        max_cached_symbols: max number of full DataFrames to cache in memory
        prebuild_index: if True, build date indices for all symbols on init
    """

    def __init__(
        self,
        data_root: str,
        encoding: str = "utf-8",
        max_cached_symbols: int = 50,
        prebuild_index: bool = False,
        volume_unit: str = "auto",
        price_adjustment: str = "adjusted",
        sector_data_path: Optional[str] = None,
        point_in_time_fundamentals_path: Optional[str] = None,
        historical_reference_path: Optional[str] = None,
        corporate_actions_path: Optional[str] = None,
        data_quality_exclusions_path: Optional[str] = None,
        strict: bool = False,
        exclude_st: bool = False,
        exclude_suspended: bool = False,
    ):
        self._root = Path(data_root)
        self._encoding = encoding
        self._max_cached = max_cached_symbols
        if volume_unit not in {"auto", "shares", "lots"}:
            raise ValueError("volume_unit must be one of: auto, shares, lots")
        if price_adjustment not in {"raw", "adjusted"}:
            raise ValueError("price_adjustment must be raw or adjusted")
        self._volume_unit = volume_unit
        self._price_adjustment = price_adjustment
        self._volume_unit_by_symbol: dict[str, str] = {}
        self._strict = strict
        self._exclude_st = bool(exclude_st)
        self._exclude_suspended = bool(exclude_suspended)
        self._metadata_path = Path(sector_data_path) if sector_data_path else None
        self._point_in_time_fundamentals_path = (
            Path(point_in_time_fundamentals_path) if point_in_time_fundamentals_path else None
        )
        self._historical_reference_path = (
            Path(historical_reference_path) if historical_reference_path else None
        )
        self._historical_reference_cache: OrderedDict[DateType, dict[str, dict]] = OrderedDict()
        self._historical_reference_cache_lock = threading.RLock()
        self._pit_fundamentals_cache: OrderedDict[DateType, dict[str, dict]] = OrderedDict()
        self._corporate_actions_path = (
            Path(corporate_actions_path) if corporate_actions_path else None
        )
        self._corporate_actions: dict[DateType, list[CorporateAction]] = {}
        self._exclusions: set[tuple[str, DateType]] = set()
        self._exclusions_path = (
            Path(data_quality_exclusions_path) if data_quality_exclusions_path else None
        )
        self._metadata: dict[str, list[dict]] = {}
        self._listing_dates: dict[str, DateType] = {}
        self._delisting_dates: dict[str, DateType] = {}
        self._metadata_capabilities: set[str] = set()

        # File map: symbol -> CSV path
        self._file_map: dict[str, Path] = {}

        # Lightweight date index: symbol -> {date: row_number}   (~2KB per stock)
        self._date_index: dict[str, dict[DateType, int]] = {}

        # LRU DataFrame cache: symbol -> pd.DataFrame (small, defaults to 50)
        self._df_cache: OrderedDict[str, pd.DataFrame] = OrderedDict()

        # Universe cache remains (just lists of strings, very small)
        self._universe_cache: dict[DateType, list[str]] = {}
        self._tradability_cache: dict[tuple[str, DateType], bool] = {}

        # Column names detected from first CSV read
        self._date_col = "date"
        self._numeric_cols = ["open", "high", "low", "close", "volume", "amount"]

        # Per-instance header cache: symbol -> column headers
        self._header_cache: dict[str, list[str]] = {}

        self._scan_files()
        self._load_metadata()
        self._load_corporate_actions()
        self._load_exclusions()

        if prebuild_index:
            self._prebuild_indices()

    # ---- File scanning ----

    def _scan_files(self) -> None:
        """Map symbol -> CSV file path."""
        if not self._root.exists():
            return
        for p in self._root.glob("*.csv"):
            symbol = p.stem
            self._file_map[symbol] = p

    def _prebuild_indices(self) -> None:
        """Build date indices for all known symbols (optional, for faster cold start)."""
        import logging

        logger = logging.getLogger(__name__)
        symbols = sorted(self._file_map.keys())
        logger.info(f"Prebuilding date indices for {len(symbols)} symbols...")
        for i, sym in enumerate(symbols):
            if i % 1000 == 0:
                logger.info(f"  {i}/{len(symbols)}")
            self._ensure_date_index(sym)
        logger.info("Date indices built.")

    # ---- Date index (lazy, tiny memory footprint) ----

    def _ensure_date_index(self, symbol: str) -> None:
        """Build date→row_number index for a symbol by reading only the date column.

        This is the key optimization: reading just 'date' is ~100x smaller than
        reading all OHLCV columns. A 10-year history (~2500 rows) → ~20KB of
        date strings, which become ~20KB of Python date objects.
        """
        if symbol in self._date_index:
            return

        path = self._file_map.get(symbol)
        if not path or not path.exists():
            self._date_index[symbol] = {}
            return

        try:
            # Read only the date column — minimal memory
            df_dates = pd.read_csv(path, usecols=["date"], encoding=self._encoding)
            if "date" not in df_dates.columns:
                self._date_index[symbol] = {}
                return

            dates = [self._parse_date(value) for value in df_dates["date"]]
            if any(value is None for value in dates):
                raise ValueError("contains an invalid date")
            if len(set(dates)) != len(dates):
                raise ValueError(f"duplicate dates in {path}")
            if dates != sorted(dates):
                raise ValueError(f"dates are not sorted in {path}")
            self._date_index[symbol] = {d: i for i, d in enumerate(dates)}
        except Exception as exc:
            message = f"Failed to index bar data for {symbol} from {path}: {exc}"
            if self._strict:
                raise ValueError(message) from exc
            logger.error(message)
            self._date_index[symbol] = {}

    def _get_df(self, symbol: str) -> Optional[pd.DataFrame]:
        """Get full DataFrame for a symbol, with LRU caching.

        Only a small number of DataFrames are cached (default 50).
        This is used when we need multiple columns (not just close price).
        """
        # Check cache first
        if symbol in self._df_cache:
            self._df_cache.move_to_end(symbol)
            return self._df_cache[symbol]

        path = self._file_map.get(symbol)
        if not path or not path.exists():
            return None

        try:
            try:
                df = pd.read_csv(path, encoding=self._encoding)
            except pd.errors.ParserError:
                # Some historical exports added a trailing adj_factor field
                # without updating the original 7-column header.  Normalize
                # that known schema evolution explicitly; reject all other
                # ragged rows instead of silently dropping data.
                df = self._read_mixed_schema_csv(path)
            df["date"] = [self._parse_date(value) for value in df["date"]]
            if any(value is None for value in df["date"]):
                raise ValueError("contains an invalid date")

            # Convert numeric columns
            for col in self._numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            # Evict oldest if cache is full
            while len(self._df_cache) >= self._max_cached:
                self._df_cache.popitem(last=False)

            self._df_cache[symbol] = df
            return df
        except Exception as exc:
            message = f"Failed to read bar data for {symbol} from {path}: {exc}"
            if self._strict:
                raise ValueError(message) from exc
            logger.error(message)
            return None

    def _read_mixed_schema_csv(self, path: Path) -> pd.DataFrame:
        """Read legacy CSVs where adj_factor was appended after the header."""
        rows = []
        with path.open("r", encoding=self._encoding, newline="") as f:
            reader = csv.reader(f)
            try:
                headers = next(reader)
            except StopIteration:
                return pd.DataFrame()
            headers = [h.strip().lstrip("\ufeff") for h in headers]
            has_adj = "adj_factor" in headers
            for line_number, values in enumerate(reader, start=2):
                if not values or all(not value.strip() for value in values):
                    continue
                if len(values) == len(headers):
                    normalized = values
                elif not has_adj and len(values) == len(headers) + 1:
                    # Known legacy transition: appended adjustment factor.
                    normalized = values
                elif len(values) == len(headers) - 1 and (
                    not has_adj or headers[-1].lower() == "adj_factor"
                ):
                    # Old rows omitted optional adjustment factor entirely.
                    normalized = values + ["1.0"]
                else:
                    raise ValueError(
                        f"Unexpected field count in {path} line {line_number}: "
                        f"expected {len(headers)} columns (or trailing adj_factor), "
                        f"found {len(values)}"
                    )
                rows.append(normalized)
        if not has_adj:
            headers = headers + ["adj_factor"]
        return pd.DataFrame(rows, columns=headers)

    def _read_specific_row(self, symbol: str, row_idx: int) -> Optional[dict]:
        """Read a specific row from CSV by row index (0-based, after header).

        Uses pd.read_csv with skiprows + nrows for efficiency — pandas will
        only parse the needed rows.
        """
        path = self._file_map.get(symbol)
        if not path:
            return None
        try:
            # skiprows = row_idx + 1 (skip header + preceding rows)
            # nrows = 1 (just the target row)
            headers = self._get_headers(symbol)
            if headers is None:
                return None
            with path.open("r", encoding=self._encoding, newline="") as f:
                reader = csv.reader(f)
                next(reader, None)
                values = None
                for _ in range(row_idx + 1):
                    values = next(reader, None)
                if values is None:
                    return None
            if len(values) == len(headers) + 1 and "adj_factor" not in headers:
                headers = headers + ["adj_factor"]
            elif len(values) == len(headers) - 1 and (
                "adj_factor" not in headers or headers[-1].lower() == "adj_factor"
            ):
                if "adj_factor" not in headers:
                    headers = headers + ["adj_factor"]
                values = values + ["1.0"]
            if len(values) != len(headers):
                raise ValueError(
                    f"Unexpected field count in {path} row {row_idx + 2}: "
                    f"expected {len(headers)}, found {len(values)}"
                )
            return dict(zip(headers, values))
        except Exception as exc:
            message = f"Failed to read row {row_idx} for {symbol} from {path}: {exc}"
            if self._strict:
                raise ValueError(message) from exc
            logger.error(message)
            return None

    def _get_headers(self, symbol: str) -> Optional[list[str]]:
        """Get CSV column headers (cached per symbol)."""
        if symbol in self._header_cache:
            return self._header_cache[symbol]
        path = self._file_map.get(symbol)
        if not path:
            return None
        try:
            df_header = pd.read_csv(path, nrows=0, encoding=self._encoding)
            headers = list(df_header.columns)
            self._header_cache[symbol] = headers
            return headers
        except Exception as exc:
            message = f"Failed to read headers for {symbol} from {path}: {exc}"
            if self._strict:
                raise ValueError(message) from exc
            logger.error(message)
            return None

    @staticmethod
    def _parse_date(value) -> Optional[DateType]:
        if isinstance(value, DateType):
            return value
        text = str(value).strip()
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d"):
            try:
                from datetime import datetime

                return datetime.strptime(text[:10] if fmt != "%Y%m%d" else text, fmt).date()
            except ValueError:
                continue
        return None

    @staticmethod
    def _number(row: dict, key: str, default: float = 0.0) -> float:
        value = row.get(key, default)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        try:
            value = float(value)
        except (TypeError, ValueError):
            return default
        return value if math.isfinite(value) else default

    @classmethod
    def _optional_row_number(cls, row: dict, keys: tuple[str, ...]) -> Optional[float]:
        for key in keys:
            value = row.get(key)
            if value not in (None, ""):
                try:
                    parsed = float(value)
                except (TypeError, ValueError):
                    raise ValueError(f"{key} must be numeric when supplied")
                if math.isnan(parsed):
                    return None
                if not math.isfinite(parsed):
                    raise ValueError(f"{key} must be finite when supplied")
                return parsed
        return None

    def _infer_symbol_volume_unit(self, symbol: str) -> Optional[str]:
        """Infer shares vs lots from valid amount/volume/close rows in a file."""
        if symbol in self._volume_unit_by_symbol:
            return self._volume_unit_by_symbol[symbol]
        path = self._file_map.get(symbol)
        if path is None:
            return None
        shares_votes = lots_votes = 0
        try:
            with path.open("r", encoding=self._encoding, newline="") as f:
                reader = csv.reader(f)
                headers = next(reader, [])
                indexes = {name.strip().lower(): i for i, name in enumerate(headers)}
                for values in reader:
                    try:
                        volume = float(values[indexes["volume"]])
                        amount = float(values[indexes["amount"]])
                        close = float(values[indexes["close"]])
                    except (KeyError, IndexError, TypeError, ValueError):
                        continue
                    if volume <= 0 or amount <= 0 or close <= 0:
                        continue
                    err_shares = abs(math.log((amount / volume) / close))
                    err_lots = abs(math.log((amount / (volume * 100)) / close))
                    if min(err_shares, err_lots) > math.log(1.5):
                        continue
                    if err_shares <= err_lots:
                        shares_votes += 1
                    else:
                        lots_votes += 1
                    if shares_votes + lots_votes >= 100:
                        break
        except (OSError, UnicodeError):
            return None
        if shares_votes == lots_votes == 0:
            return None
        unit = "shares" if shares_votes > lots_votes else "lots"
        self._volume_unit_by_symbol[symbol] = unit
        return unit

    def _normalized_volume(self, row: dict, symbol: str) -> int:
        volume = self._number(row, "volume", 0.0)
        if not math.isfinite(volume) or volume < 0:
            raise ValueError(f"{symbol}: volume must be a finite non-negative value")
        if volume == 0 or self._volume_unit == "shares":
            return int(volume)
        if self._volume_unit == "lots":
            return int(volume * 100)

        amount = self._number(row, "amount", 0.0)
        close = self._number(row, "close", 0.0)
        if amount <= 0 or close <= 0:
            unit = self._infer_symbol_volume_unit(symbol)
            if unit is None:
                raise ValueError(
                    f"Cannot infer volume units for {symbol}: no valid amount/volume/close "
                    "samples; set volume_unit to 'shares' or 'lots' explicitly"
                )
            return int(volume * 100) if unit == "lots" else int(volume)
        price_if_shares = amount / volume
        price_if_lots = amount / (volume * 100)
        err_shares = abs(math.log(price_if_shares / close)) if price_if_shares > 0 else math.inf
        err_lots = abs(math.log(price_if_lots / close)) if price_if_lots > 0 else math.inf
        best_error = min(err_shares, err_lots)
        if best_error > math.log(1.5):
            raise ValueError(
                f"Cannot infer volume units for {symbol}: amount/volume is inconsistent "
                "with the bar price; configure volume_unit explicitly"
            )
        unit = "shares" if err_shares <= err_lots else "lots"
        self._volume_unit_by_symbol[symbol] = unit
        return int(volume if unit == "shares" else volume * 100)

    def _row_to_bar(self, row: dict, symbol: str) -> Optional[Bar]:
        """Convert a CSV row dict to a Bar object."""
        try:
            d = row.get("date")
            if not isinstance(d, DateType):
                d = self._parse_date(d)
            if d is None:
                raise ValueError("invalid date")
            raw_open = float(row["open"])
            raw_high = float(row["high"])
            raw_low = float(row["low"])
            raw_close = float(row["close"])
            adj_factor = self._number(row, "adj_factor", 1.0)
            multiplier = adj_factor if self._price_adjustment == "adjusted" else 1.0
            reference_close = self._optional_row_number(
                row, ("prev_close", "pre_close", "reference_prev_close", "reference_close")
            )
            if reference_close is not None and self._price_adjustment == "adjusted":
                reference_close *= multiplier
            return Bar(
                symbol=symbol,
                date=d,
                open=raw_open * multiplier,
                high=raw_high * multiplier,
                low=raw_low * multiplier,
                close=raw_close * multiplier,
                volume=self._normalized_volume(row, symbol),
                amount=self._number(row, "amount", 0.0) * multiplier,
                adj_factor=adj_factor,
                prev_close=reference_close,
                price_mode=self._price_adjustment,
            )
        except (KeyError, ValueError, TypeError) as exc:
            message = f"Malformed bar for {symbol}: {row}"
            if self._strict:
                raise ValueError(message) from exc
            logger.error(message)
            return None

    # ---- DataSource interface ----

    def get_bar(self, symbol: str, d: DateType) -> Optional[Bar]:
        """Return a single bar, or None if no data (suspension/holiday).

        Uses date index for O(1) lookup, then reads just the needed row from CSV.
        """
        symbol = self._clean_symbol(symbol)
        if (symbol, d) in self._exclusions:
            return None
        # Ensure we have the date index
        self._ensure_date_index(symbol)
        idx = self._date_index.get(symbol, {})

        row_num = idx.get(d)
        if row_num is None:
            return None

        # Try the LRU DataFrame cache first (faster for repeated access)
        df = self._df_cache.get(symbol)
        if df is not None:
            self._df_cache.move_to_end(symbol)
            if row_num < len(df):
                row = df.iloc[row_num]
                d_val = row.get("date", row.name if isinstance(row, pd.Series) else None)
                if isinstance(d_val, pd.Timestamp):
                    d_val = d_val.date()
                if d_val == d:
                    try:
                        return self._row_to_bar(row.to_dict(), symbol)
                    except (ValueError, TypeError):
                        pass  # Fall through to file read

        # Fallback: read just the needed row from disk
        row_dict = self._read_specific_row(symbol, row_num)
        if row_dict is None:
            return None
        return self._row_to_bar(row_dict, symbol)

    def get_bars(self, symbols: list[str], start: DateType, end: DateType) -> dict[str, list[Bar]]:
        """Return bars for multiple symbols over a date range. Sorted ascending.

        Optimized: if the range is a single date, uses the fast single-row path.
        For wider ranges, loads the full DataFrame (cached) and slices.
        """
        result = {}

        for sym in symbols:
            self._ensure_date_index(sym)
            idx = self._date_index.get(sym, {})

            if not idx:
                continue

            # Find row range for the date range
            matching_rows = [
                (d, row_num)
                for d, row_num in idx.items()
                if start <= d <= end and (self._clean_symbol(sym), d) not in self._exclusions
            ]
            if not matching_rows:
                continue

            matching_rows.sort(key=lambda x: x[1])  # sort by row number

            # If requesting a single date, use fast path
            if len(matching_rows) == 1:
                bar = self.get_bar(sym, matching_rows[0][0])
                if bar:
                    result[sym] = [bar]
                continue

            # For wider ranges, load the DataFrame (will be cached)
            df = self._get_df(sym)
            if df is None:
                continue

            rows = df.iloc[[r for _, r in matching_rows]]
            bars = []
            for _, row in rows.iterrows():
                bar = self._row_to_bar(row.to_dict(), sym)
                if bar:
                    bars.append(bar)
            if bars:
                result[sym] = bars

        return result

    def get_universe(self, d: DateType) -> list[str]:
        """Return tradable universe for a given date.

        Uses lightweight date index — does NOT load all bar data.
        Caches per-date results since universe rarely changes intraday.
        """
        if d in self._universe_cache:
            return self._universe_cache[d]

        symbols = []
        for sym in self._file_map:
            self._ensure_date_index(sym)
            listing = self._listing_dates.get(sym)
            delisting = self._delisting_dates.get(sym)
            if listing is not None and d < listing:
                continue
            if delisting is not None and d > delisting:
                continue
            if self.get_is_suspended(sym, d):
                continue
            if self._exclude_st and self.get_is_st(sym, d):
                continue
            if d in self._date_index.get(sym, {}):
                if (self._clean_symbol(sym), d) in self._exclusions:
                    continue
                if self._exclude_suspended and not self._has_positive_volume(sym, d):
                    continue
                symbols.append(sym)

        self._universe_cache[d] = symbols
        return symbols

    def has_data(self, symbol: str, d: DateType) -> bool:
        """Check if symbol has data on a given date (not suspended)."""
        symbol = self._clean_symbol(symbol)
        if (symbol, d) in self._exclusions:
            return False
        listing = self._listing_dates.get(symbol)
        delisting = self._delisting_dates.get(symbol)
        if listing is not None and d < listing:
            return False
        if delisting is not None and d > delisting:
            return False
        if self.get_is_suspended(symbol, d):
            return False
        if self._exclude_st and self.get_is_st(symbol, d):
            return False
        self._ensure_date_index(symbol)
        if d not in self._date_index.get(symbol, {}):
            return False
        return not self._exclude_suspended or self._has_positive_volume(symbol, d)

    def _has_positive_volume(self, symbol: str, d: DateType) -> bool:
        key = (self._clean_symbol(symbol), d)
        if key in self._tradability_cache:
            return self._tradability_cache[key]
        bar = self.get_bar(symbol, d)
        result = bar is not None and bar.volume > 0
        self._tradability_cache[key] = result
        return result

    def preload(self, symbols: list[str], start: DateType, end: DateType) -> None:
        """Pre-load date indices (NOT bar data) for given symbols.

        This is a no-op in the streaming model — date indices are built
        lazily on first access. Call _ensure_date_index() if you want to
        force index building.
        """
        for sym in symbols:
            self._ensure_date_index(sym)

    def available_symbols(self) -> list[str]:
        """Return all symbols that have CSV files on disk."""
        return sorted(self._file_map.keys())

    def get_trading_days(self, start: DateType, end: DateType) -> list[DateType]:
        """Return the sorted union of observed bar dates in ``[start, end]``."""
        dates = set()
        for symbol in self._file_map:
            self._ensure_date_index(symbol)
            dates.update(d for d in self._date_index[symbol] if start <= d <= end)
        return sorted(dates)

    @staticmethod
    def _clean_symbol(value: str) -> str:
        return str(value).strip().upper().replace(".SZ", "").replace(".SH", "").replace(".BJ", "")

    def _load_metadata(self) -> None:
        """Load optional point-in-time exposure, sector, ST and listing metadata CSV."""
        if self._metadata_path is None:
            return
        if not self._metadata_path.is_file():
            raise FileNotFoundError(f"Sector/status metadata file not found: {self._metadata_path}")
        with self._metadata_path.open("r", encoding=self._encoding, newline="") as f:
            reader = csv.DictReader(f)
            fields = {
                name.lstrip("\ufeff").strip().lower(): name for name in (reader.fieldnames or [])
            }
            symbol_col = next(
                (fields[k] for k in ("symbol", "stock_code", "code") if k in fields), None
            )
            if not symbol_col:
                raise ValueError(
                    f"Metadata CSV needs a symbol/stock_code/code column: {self._metadata_path}"
                )
            date_col = next(
                (fields[k] for k in ("date", "effective_date", "start_date") if k in fields), None
            )
            end_col = next(
                (fields[k] for k in ("effective_to", "end_date", "status_end_date") if k in fields),
                None,
            )
            sector_col = next((fields[k] for k in ("sector", "industry") if k in fields), None)
            market_cap_col = next(
                (
                    fields[k]
                    for k in ("market_cap", "market_value", "total_market_cap")
                    if k in fields
                ),
                None,
            )
            float_shares_col = fields.get("float_shares")
            pe_ratio_col = next(
                (fields[k] for k in ("pe_ratio", "pe", "price_earnings") if k in fields),
                None,
            )
            pb_ratio_col = next(
                (fields[k] for k in ("pb_ratio", "pb", "price_book") if k in fields),
                None,
            )
            st_col = next((fields[k] for k in ("is_st", "st") if k in fields), None)
            suspended_col = next(
                (fields[k] for k in ("is_suspended", "suspended", "is_halted") if k in fields), None
            )
            listing_col = next(
                (fields[k] for k in ("listing_date", "list_date") if k in fields), None
            )
            delisting_col = next(
                (fields[k] for k in ("delisting_date", "delist_date") if k in fields), None
            )
            for row in reader:
                symbol = self._clean_symbol(row.get(symbol_col, ""))
                if not symbol:
                    continue
                record_date = None
                if date_col and row.get(date_col):
                    record_date = self._parse_date(row[date_col])
                    if record_date is None:
                        raise ValueError(f"Invalid metadata date: {row[date_col]}")
                record = {"date": record_date, "effective_to": None}
                if end_col and row.get(end_col):
                    record["effective_to"] = self._parse_date(row[end_col])
                    if record["effective_to"] is None:
                        raise ValueError(f"Invalid metadata effective_to: {row[end_col]}")
                if sector_col:
                    record["sector"] = (row.get(sector_col) or "").strip()
                    self._metadata_capabilities.add("sector")
                if market_cap_col and row.get(market_cap_col):
                    try:
                        market_cap = float(row[market_cap_col])
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"Invalid market cap: {row[market_cap_col]!r}") from exc
                    if not math.isfinite(market_cap) or market_cap <= 0:
                        raise ValueError(f"Market cap must be positive and finite: {market_cap!r}")
                    record["market_cap"] = market_cap
                    self._metadata_capabilities.add("market_cap")
                if float_shares_col and row.get(float_shares_col):
                    float_shares = float(row[float_shares_col])
                    if record_date is None or not math.isfinite(float_shares) or float_shares <= 0:
                        raise ValueError("float_shares requires a dated, positive share count")
                    record["float_shares"] = float_shares
                    self._metadata_capabilities.add("float_shares")
                for field_name, column in (
                    ("pe_ratio", pe_ratio_col),
                    ("pb_ratio", pb_ratio_col),
                ):
                    if column and row.get(column):
                        try:
                            ratio = float(row[column])
                        except (TypeError, ValueError) as exc:
                            raise ValueError(f"Invalid {field_name}: {row[column]!r}") from exc
                        if not math.isfinite(ratio):
                            raise ValueError(f"{field_name} must be finite: {ratio!r}")
                        record[field_name] = ratio
                        self._metadata_capabilities.add(field_name)
                if st_col:
                    value = (row.get(st_col) or "").strip().lower()
                    record["is_st"] = value in {"1", "true", "yes", "y", "st", "*st"}
                    self._metadata_capabilities.add("is_st")
                if suspended_col:
                    value = (row.get(suspended_col) or "").strip().lower()
                    record["is_suspended"] = value in {
                        "1",
                        "true",
                        "yes",
                        "y",
                        "suspended",
                        "halted",
                    }
                    self._metadata_capabilities.add("is_suspended")
                self._metadata.setdefault(symbol, []).append(record)
                if listing_col and row.get(listing_col):
                    listing_date = self._parse_date(row[listing_col])
                    if listing_date is None:
                        raise ValueError(f"Invalid listing date: {row[listing_col]}")
                    self._listing_dates[symbol] = listing_date
                    self._metadata_capabilities.add("listing_date")
                if delisting_col and row.get(delisting_col):
                    delisting_date = self._parse_date(row[delisting_col])
                    if delisting_date is None:
                        raise ValueError(f"Invalid delisting date: {row[delisting_col]}")
                    self._delisting_dates[symbol] = delisting_date
                    self._metadata_capabilities.add("delisting_date")
        for records in self._metadata.values():
            records.sort(key=lambda r: r["date"] or DateType.min)

    def _load_corporate_actions(self) -> None:
        """Load optional actions CSV keyed by ex_date."""
        if self._corporate_actions_path is None:
            return
        if not self._corporate_actions_path.is_file():
            raise FileNotFoundError(
                f"Corporate actions file not found: {self._corporate_actions_path}"
            )
        with self._corporate_actions_path.open("r", encoding=self._encoding, newline="") as f:
            reader = csv.DictReader(f)
            fields = {
                name.lstrip("\ufeff").strip().lower(): name for name in (reader.fieldnames or [])
            }
            symbol_col = next(
                (fields[k] for k in ("symbol", "stock_code", "code") if k in fields), None
            )
            date_col = next(
                (fields[k] for k in ("ex_date", "date", "effective_date") if k in fields), None
            )
            type_col = next((fields[k] for k in ("action_type", "type") if k in fields), None)
            if not symbol_col or not date_col or not type_col:
                raise ValueError(
                    "Corporate actions CSV needs symbol, ex_date and action_type columns"
                )
            for row in reader:
                symbol = self._clean_symbol(row.get(symbol_col, ""))
                action_date = self._parse_date(row.get(date_col, ""))
                action_type = (row.get(type_col) or "").strip().lower()
                if not symbol or action_date is None or not action_type:
                    continue

                def number(name: str, default: float = 0.0) -> float:
                    col = fields.get(name)
                    if not col or row.get(col, "") in (None, ""):
                        return default
                    try:
                        return float(row[col])
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"Invalid corporate action numeric field {name}: {row.get(col)!r}"
                        ) from exc

                action = CorporateAction(
                    symbol=symbol,
                    ex_date=action_date,
                    action_type=action_type,
                    cash_dividend=number("cash_dividend"),
                    share_dividend=number("share_dividend"),
                    split_ratio=number("split_ratio", 1.0),
                    rights_price=number("rights_price"),
                    rights_ratio=number("rights_ratio"),
                )
                errors = action.validate()
                if errors:
                    raise ValueError(
                        f"Invalid corporate action {symbol} {action_date}: {', '.join(errors)}"
                    )
                self._corporate_actions.setdefault(action_date, []).append(action)

    def _load_exclusions(self) -> None:
        """Load explicit symbol/date quarantine entries without editing raw data."""
        if self._exclusions_path is None:
            return
        if not self._exclusions_path.is_file():
            raise FileNotFoundError(
                f"Data quality exclusions file not found: {self._exclusions_path}"
            )
        with self._exclusions_path.open("r", encoding=self._encoding, newline="") as f:
            reader = csv.DictReader(f)
            fields = {
                name.lstrip("\ufeff").strip().lower(): name for name in (reader.fieldnames or [])
            }
            symbol_col = next(
                (fields[k] for k in ("symbol", "stock_code", "code") if k in fields), None
            )
            date_col = next((fields[k] for k in ("date", "trade_date") if k in fields), None)
            if not symbol_col or not date_col:
                raise ValueError("Data quality exclusions CSV needs symbol and date columns")
            for row in reader:
                symbol = self._clean_symbol(row.get(symbol_col, ""))
                d = self._parse_date(row.get(date_col, ""))
                if symbol and d is not None:
                    self._exclusions.add((symbol, d))

    def _metadata_at(self, symbol: str, d: DateType) -> dict:
        records = self._metadata.get(self._clean_symbol(symbol), ())
        applicable = [
            r
            for r in records
            if (r["date"] is None or r["date"] <= d)
            and (r.get("effective_to") is None or d <= r["effective_to"])
        ]
        return applicable[-1] if applicable else {}

    def get_sector(self, symbol: str, d: DateType) -> str:
        return str(self._metadata_at(symbol, d).get("sector", ""))

    def get_fundamentals(self, symbols: list[str], d: DateType, fields: list[str]):
        requested = set(fields)
        pit = (
            self._point_in_time_fundamentals_at(d) if self._point_in_time_fundamentals_path else {}
        )
        historical = self._historical_reference_at(d) if self._historical_reference_path else {}
        result = {}
        for symbol in symbols:
            record = self._metadata_at(symbol, d)
            pit_record = pit.get(self._clean_symbol(symbol), {})
            historical_record = historical.get(self._clean_symbol(symbol), {})
            result[symbol] = {
                field: value
                for field in requested
                if (value := record.get(field, pit_record.get(field, historical_record.get(field))))
                is not None
            }
        return result

    def _point_in_time_fundamentals_at(self, d: DateType) -> dict[str, dict]:
        """Read PIT facts effective on a signal date from its compact daily partition."""
        with self._historical_reference_cache_lock:
            cached = self._pit_fundamentals_cache.get(d)
            if cached is not None:
                self._pit_fundamentals_cache.move_to_end(d)
                return cached
            path = self._point_in_time_fundamentals_path / f"{d:%Y%m%d}.csv"
            if not path.is_file():
                return {}
            records = {}
            with path.open("r", encoding=self._encoding, newline="") as stream:
                for row in csv.DictReader(stream):
                    symbol = self._clean_symbol(row.get("symbol", ""))
                    if not symbol:
                        continue
                    records[symbol] = {
                        field: float(row[field])
                        for field in ("market_cap", "total_market_cap", "pe_ratio")
                        if row.get(field) not in (None, "")
                    }
            self._pit_fundamentals_cache[d] = records
            while len(self._pit_fundamentals_cache) > 4:
                self._pit_fundamentals_cache.popitem(last=False)
            return records

    def _historical_reference_at(self, d: DateType) -> dict[str, dict]:
        """Load PB facts from the prior trading date's historical reference snapshot."""
        if "000300" not in self._file_map:
            raise ValueError("Historical reference lookup requires the 000300 trading calendar")
        self._ensure_date_index("000300")
        calendar = sorted(self._date_index["000300"])
        partition_index = bisect_left(calendar, d) - 1
        if partition_index < 0:
            return {}
        partition_day = calendar[partition_index]
        with self._historical_reference_cache_lock:
            cached = self._historical_reference_cache.get(partition_day)
            if cached is not None:
                self._historical_reference_cache.move_to_end(partition_day)
                return cached

            path = self._historical_reference_path / f"{partition_day:%Y%m%d}.jsonl.gz"
            if not path.is_file():
                return {}

            records = {}
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    payload = json.loads(line)
                    row = payload.get("data", payload)
                    partition_date = row.get("trade_date") or payload.get("partition")
                    if partition_date:
                        parsed_partition_date = self._parse_date(partition_date)
                        if parsed_partition_date != partition_day:
                            raise ValueError(
                                f"Historical reference row date {partition_date!r} does not match "
                                f"partition date {partition_day} in {path} line {line_number}"
                            )
                    symbol = self._clean_symbol(
                        row.get("code") or row.get("symbol") or row.get("secu_code") or ""
                    )
                    if not symbol:
                        continue
                    record = {}
                    for target, candidates in (("pb_ratio", ("pb_mrq", "pb_ratio")),):
                        raw_value = next(
                            (
                                row.get(candidate)
                                for candidate in candidates
                                if row.get(candidate) is not None
                            ),
                            None,
                        )
                        if raw_value in (None, ""):
                            continue
                        try:
                            value = float(raw_value)
                        except (TypeError, ValueError) as exc:
                            raise ValueError(
                                f"Invalid historical {target} in {path} line {line_number}: "
                                f"{raw_value!r}"
                            ) from exc
                        if math.isfinite(value):
                            record[target] = value
                    if record:
                        records[symbol] = record

            self._historical_reference_cache[partition_day] = records
            while len(self._historical_reference_cache) > 4:
                self._historical_reference_cache.popitem(last=False)
            return records

    def get_is_st(self, symbol: str, d: DateType) -> bool:
        return bool(self._metadata_at(symbol, d).get("is_st", False))

    def get_is_suspended(self, symbol: str, d: DateType) -> bool:
        return bool(self._metadata_at(symbol, d).get("is_suspended", False))

    def get_metadata_coverage(self) -> dict:
        """Return point-in-time metadata coverage; missing metadata is visible."""
        symbols = set(self._file_map)
        by_field = {
            "is_st": sum(
                1 for s in symbols if any("is_st" in r for r in self._metadata.get(s, ()))
            ),
            "is_suspended": sum(
                1 for s in symbols if any("is_suspended" in r for r in self._metadata.get(s, ()))
            ),
            "listing_date": sum(1 for s in symbols if s in self._listing_dates),
            "delisting_date": sum(1 for s in symbols if s in self._delisting_dates),
            "sector": sum(
                1 for s in symbols if any(r.get("sector") for r in self._metadata.get(s, ()))
            ),
            "market_cap": sum(
                1 for s in symbols if any("market_cap" in r for r in self._metadata.get(s, ()))
            ),
            "float_shares": sum(
                1 for s in symbols if any("float_shares" in r for r in self._metadata.get(s, ()))
            ),
            "pe_ratio": sum(
                1 for s in symbols if any("pe_ratio" in r for r in self._metadata.get(s, ()))
            ),
            "pb_ratio": sum(
                1 for s in symbols if any("pb_ratio" in r for r in self._metadata.get(s, ()))
            ),
        }
        capabilities = set(self._metadata_capabilities)
        if self._point_in_time_fundamentals_path is not None:
            capabilities.update({"market_cap", "total_market_cap", "pe_ratio"})
        if self._historical_reference_path is not None:
            capabilities.add("pb_ratio")
        total = len(symbols)
        return {
            "metadata_file_configured": self._metadata_path is not None,
            "symbols": total,
            "coverage_by_field": by_field,
            "coverage_ratio_by_field": {
                key: (value / total if total else 0.0) for key, value in by_field.items()
            },
            "capabilities": sorted(capabilities),
            "exclude_st": self._exclude_st,
            "exclude_suspended": self._exclude_suspended,
        }

    def get_price_adjustment_metadata(self) -> dict:
        """Describe the explicit price convention used by this source.

        The source does not infer vendor semantics from a few rows.  It records
        the configured convention and whether OHLC/amount were normalized so a
        run can be reproduced and audited without claiming unsupported proof
        about the upstream vendor.
        """
        return {
            "configured_mode": self._price_adjustment,
            "source_mode_assumed": self._price_adjustment,
            "ohlc_and_amount_normalized": self._price_adjustment == "adjusted",
            "adjustment_factor_column": "adj_factor",
            "source_files": len(self._file_map),
        }

    def get_listing_date(self, symbol: str) -> Optional[DateType]:
        return self._listing_dates.get(self._clean_symbol(symbol))

    def get_delisting_date(self, symbol: str) -> Optional[DateType]:
        return self._delisting_dates.get(self._clean_symbol(symbol))

    def get_corporate_actions(self, d: DateType) -> list[CorporateAction]:
        return list(self._corporate_actions.get(d, ()))

    # ---- Batch operations (memory-efficient) ----

    def get_close_prices_batch(self, symbols: list[str], d: DateType) -> dict[str, float]:
        """Batch-get close prices for multiple symbols on a single date.

        Much faster than calling get_close_price() N times because:
        1. Date index lookups are O(1) per symbol
        2. For cached DataFrames, extraction is vectorized
        3. For uncached symbols, reads just one row per CSV

        Returns:
            {symbol: close_price}, only includes symbols with valid data.
        """
        result = {}
        for sym in symbols:
            price = self.get_close_price(sym, d)
            if price is not None:
                result[sym] = price
        return result

    # ---- Cache management ----

    def clear_cache(self) -> None:
        """Clear all caches to free memory."""
        self._df_cache.clear()
        self._universe_cache.clear()

    def clear_bar_cache(self) -> None:
        """Clear only the DataFrame cache, keeping date indices."""
        self._df_cache.clear()

    @property
    def cache_stats(self) -> dict:
        """Return cache statistics for monitoring."""
        total_dates = sum(len(idx) for idx in self._date_index.values())
        return {
            "symbols_indexed": len(self._date_index),
            "total_date_entries": total_dates,
            "approx_index_memory_mb": total_dates * 40 / (1024 * 1024),  # ~40 bytes per date entry
            "df_cache_size": len(self._df_cache),
            "df_cache_max": self._max_cached,
            "universe_cache_entries": len(self._universe_cache),
        }
