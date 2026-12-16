"""Minute-level intraday statistics pre-computed from hs_quant_base_*.json.

For each stock on each trading day, compute:
  - max_intraday_gain: highest price relative to prev_close
  - min_intraday_gain: lowest price relative to prev_close
  - hit_limit_up: whether price touched the 10% limit-up board
  - in_buy_range: whether price was in [7%, 9.9%] range during trade hours
  - vwap: volume-weighted average price
  - total_volume, total_amount: daily aggregates
  - open_price, high_price, low_price, close_price

Usage:
    stats = MinuteStatsCache("D:/tool/dataset/quant_data")
    stats.build(start_date, end_date)
    s = stats.get("000001", date(2026,1,5))
    # s = {max_gain: 0.085, hit_limit_up: False, in_buy_range: True, ...}
"""

import json
import logging
import os
import pickle
from collections import defaultdict
from datetime import date as DateType
from typing import Optional

logger = logging.getLogger(__name__)


class MinuteStatsCache:
    """Pre-computed intraday statistics cache."""

    def __init__(self, quant_dir: str, cache_path: str = ""):
        self._quant_dir = quant_dir
        self._cache_path = cache_path or os.path.join(quant_dir, "..", "minute_stats_cache.pkl")
        self._data: dict[DateType, dict[str, dict]] = defaultdict(dict)
        self._built = False

    def build(self, start: DateType, end: DateType) -> "MinuteStatsCache":
        """Build intraday stats for all trading days in range."""
        import glob

        files = sorted(glob.glob(os.path.join(self._quant_dir, "hs_quant_base_*.json")))

        for filepath in files:
            basename = os.path.basename(filepath)
            date_str = basename.replace("hs_quant_base_", "").replace(".json", "")
            try:
                dt = DateType(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
            except ValueError:
                continue
            if dt < start or dt > end:
                continue

            day_stats = self._process_file(filepath)
            if day_stats:
                self._data[dt] = day_stats
            logger.debug(f"MinuteStats: {date_str} → {len(day_stats)} stocks")

        self._built = True
        logger.info(
            f"MinuteStats built: {len(self._data)} days, {sum(len(v) for v in self._data.values())} stock-days"
        )
        return self

    def _process_file(self, filepath: str) -> dict:
        """Process one hs_quant_base_*.json file."""
        stats = {}
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                for symbol, content in data.items():
                    if not isinstance(content, dict):
                        continue
                    s = self._compute_stock_stats(symbol, content)
                    if s:
                        stats[symbol] = s
        return stats

    def _compute_stock_stats(self, symbol: str, content: dict) -> Optional[dict]:
        """Compute intraday stats for one stock."""
        info = content.get("i", [])
        minute_bars = content.get("d", [])
        if not minute_bars or len(info) < 2:
            return None

        prev_close = float(info[0]) if len(info) > 0 else 0.0
        if prev_close <= 0:
            return None

        opens = []
        highs = []
        lows = []
        closes = []
        volumes = []
        amounts = []

        for bar in minute_bars:
            try:
                o = float(bar[1])
                h = float(bar[2])
                low = float(bar[3])
                c = float(bar[4])
                v = int(float(bar[5])) if len(bar) > 5 else 0
                a = float(bar[6]) if len(bar) > 6 else 0.0
            except (IndexError, ValueError, TypeError):
                continue
            opens.append(o)
            highs.append(h)
            lows.append(low)
            closes.append(c)
            volumes.append(v)
            amounts.append(a)

        if not opens:
            return None

        max_price = max(highs)
        min_price = min(lows)
        max_gain = max_price / prev_close - 1
        min_gain = min_price / prev_close - 1
        close_price = closes[-1]
        open_price = opens[0]
        total_volume = sum(volumes)
        total_amount = sum(amounts)
        vwap = total_amount / total_volume if total_volume > 0 else close_price
        limit_up_price = round(prev_close * 1.1, 2)
        hit_limit_up = max_price >= limit_up_price * 0.999

        # Check if price was in [7%, 10%] buy range at any point during trade hours
        # (Minutes after 09:42, before 14:51 — use indices ~12 to ~230 out of 240)
        trade_bars = minute_bars[12:230] if len(minute_bars) > 12 else minute_bars
        in_buy_range = False
        for bar in trade_bars:
            try:
                h = float(bar[2])
            except (IndexError, ValueError, TypeError):
                continue
            gain = h / prev_close - 1
            if 0.07 <= gain <= 0.099:
                in_buy_range = True
                break

        # Also check: was the rate in buy range near close? (14:51 proxy = bar index ~220)
        near_close_bars = minute_bars[200:] if len(minute_bars) > 200 else minute_bars
        near_close_in_range = False
        for bar in near_close_bars:
            try:
                h = float(bar[2])
            except (IndexError, ValueError, TypeError):
                continue
            gain_h = h / prev_close - 1
            if 0.07 <= gain_h <= 0.099:
                near_close_in_range = True
                break

        # MA spread at close proxy (simple: use close price as "current" MA element)
        # We don't have MA computed intraday, but we can estimate from daily bars
        # For now just flag whether the stock was in the buy zone

        return {
            "prev_close": prev_close,
            "open": open_price,
            "high": max_price,
            "low": min_price,
            "close": close_price,
            "max_gain": max_gain,
            "min_gain": min_gain,
            "hit_limit_up": hit_limit_up,
            "in_buy_range": in_buy_range,
            "near_close_in_range": near_close_in_range,
            "vwap": vwap,
            "volume": total_volume,
            "amount": total_amount,
        }

    def get(self, symbol: str, d: DateType) -> Optional[dict]:
        if not self._built:
            return None
        return self._data.get(d, {}).get(symbol)

    def get_day_stats(self, d: DateType) -> dict[str, dict]:
        return self._data.get(d, {})

    def save(self, path: str = ""):
        p = path or self._cache_path
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        # Convert defaultdict to regular dict for pickling
        data = {str(k): v for k, v in self._data.items()}
        with open(p, "wb") as f:
            pickle.dump(data, f)
        logger.info(f"MinuteStats saved to {p} ({len(data)} days)")

    def load(self, path: str = ""):
        p = path or self._cache_path
        if not os.path.exists(p):
            logger.warning(f"MinuteStats cache not found: {p}")
            return False
        with open(p, "rb") as f:
            data = pickle.load(f)

        self._data = defaultdict(dict)
        for k, v in data.items():
            dt = DateType.fromisoformat(k) if isinstance(k, str) else k
            self._data[dt] = v
        self._built = True
        logger.info(f"MinuteStats loaded: {len(self._data)} days")
        return True
