"""On-demand stock bar reader for training pipelines.

Replaces bulk bar_data dict loading with streaming CSV access.
Uses CsvDataSource for date index, reads full DataFrames only when
needed and discards them after use.
"""

import os
import glob
import logging
from collections import OrderedDict
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class StockBarReader:
    """Reads daily bar data from CSV files on demand.

    Keeps a lightweight date index for all symbols (~10MB for 5000 stocks)
    and a small LRU cache of full DataFrames (default 20) for repeated access
    to the same stock during batch processing.

    Usage:
        reader = StockBarReader("D:/tool/dataset/csv_data")
        codes = reader.codes()
        for code in codes:
            arr = reader.get_arrays(code)
            # compute features, then arr is automatically evicted from cache
    """

    def __init__(self, data_root: str, max_cache: int = 20):
        self._root = data_root
        self._max_cache = max_cache
        self._file_map: dict[str, str] = {}
        self._date_index: dict[str, set] = {}  # symbol -> set of dates
        self._df_cache: OrderedDict[str, pd.DataFrame] = OrderedDict()
        self._scan()

    def _scan(self):
        """Map symbol -> CSV path."""
        for f in glob.glob(os.path.join(self._root, "*.csv")):
            sym = os.path.basename(f).replace(".csv", "")
            self._file_map[sym] = f

    def codes(self) -> list[str]:
        return sorted(self._file_map.keys())

    def has_code(self, code: str) -> bool:
        return code in self._file_map

    def _ensure_date_index(self, code: str):
        """Load only the date column to build index (tiny memory)."""
        if code in self._date_index:
            return
        path = self._file_map.get(code)
        if not path:
            self._date_index[code] = set()
            return
        try:
            df = pd.read_csv(path, usecols=["date"])
            self._date_index[code] = set(pd.to_datetime(df["date"]).dt.date)
        except Exception:
            self._date_index[code] = set()

    def has_date(self, code: str, d: date) -> bool:
        self._ensure_date_index(code)
        return d in self._date_index.get(code, set())

    def get_df(self, code: str) -> Optional[pd.DataFrame]:
        """Get full DataFrame for a stock, with LRU caching."""
        if code in self._df_cache:
            self._df_cache.move_to_end(code)
            return self._df_cache[code]

        path = self._file_map.get(code)
        if not path:
            return None

        try:
            df = pd.read_csv(path)
            df["date"] = pd.to_datetime(df["date"]).dt.date
            for col in ["close", "high", "low", "volume", "open", "amount"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.sort_values("date")
            df = df.dropna(subset=["close", "high", "low"])

            if len(df) < 30:
                return None

            # Evict oldest if cache full
            while len(self._df_cache) >= self._max_cache:
                self._df_cache.popitem(last=False)

            self._df_cache[code] = df
            return df
        except Exception:
            return None

    def get_arrays(
        self, code: str, ref_date: Optional[date] = None
    ) -> Optional[dict[str, np.ndarray]]:
        """Get numpy arrays of OHLCV data, optionally truncated before ref_date.

        Returns:
            dict with keys: dates, closes, highs, lows, volumes, opens
            or None if insufficient data.
        """
        df = self.get_df(code)
        if df is None:
            return None

        if ref_date is not None:
            df = df[df["date"] <= ref_date]

        if len(df) < 30:
            return None

        return {
            "dates": df["date"].values,
            "closes": df["close"].values.astype(float),
            "highs": df["high"].values.astype(float),
            "lows": df["low"].values.astype(float),
            "volumes": df["volume"].values.astype(float),
            "opens": df["open"].values.astype(float),
        }

    def find_limit_up_leaders(
        self, min_days: int = 5, minute_start: Optional[date] = None
    ) -> list[dict]:
        """Stream through all CSVs to find stocks with consecutive limit-up days.

        Returns list of {code, first_limit_date, rally_return}, sorted by recency.
        """
        leaders = []
        for code in self.codes():
            df = self.get_df(code)
            if df is None:
                continue

            closes = df["close"].values.astype(float)
            dates = df["date"].values
            n = len(closes)

            # Find limit-up days (close >= prev_close * 1.098)
            limit_up = np.zeros(n, dtype=bool)
            for i in range(1, n):
                if closes[i - 1] > 0:
                    limit_up[i] = (closes[i] / closes[i - 1] - 1) >= 0.098

            # Find longest consecutive sequence
            best_start, best_count, count = 0, 0, 0
            for i in range(len(limit_up)):
                if limit_up[i]:
                    count += 1
                    if count > best_count:
                        best_count = count
                        best_start = i - count + 1
                else:
                    count = 0

            if best_count >= min_days and best_start > 0:
                first_date = dates[best_start]
                if hasattr(first_date, "date"):
                    first_date = first_date.date() if hasattr(first_date, "date") else first_date
                # Rally return: close at end of limit-up streak vs pre-streak close
                end_idx = min(best_start + best_count, n - 1)
                rally_ret = float(closes[end_idx] / closes[best_start - 1] - 1)

                if minute_start is None or first_date >= minute_start:
                    leaders.append(
                        {
                            "code": code,
                            "first_limit_date": first_date,
                            "rally_return": rally_ret,
                        }
                    )

            # Clear cached DF to free memory (keep only recent)
            if code in self._df_cache:
                del self._df_cache[code]

        leaders.sort(key=lambda x: x["first_limit_date"], reverse=True)
        return leaders

    def build_date_range(
        self, start: date, end: date, codes: Optional[list[str]] = None
    ) -> list[date]:
        """Get all unique trading dates in range across given codes."""
        all_dates = set()
        for code in codes or self.codes():
            self._ensure_date_index(code)
            for d in self._date_index.get(code, set()):
                if start <= d <= end:
                    all_dates.add(d)
        return sorted(all_dates)

    def clear_cache(self):
        self._df_cache.clear()

    @property
    def cache_stats(self) -> dict:
        total_dates = sum(len(idx) for idx in self._date_index.values())
        return {
            "symbols": len(self._file_map),
            "date_index_entries": total_dates,
            "approx_index_mb": total_dates * 40 / (1024 * 1024),
            "df_cache_size": len(self._df_cache),
        }
