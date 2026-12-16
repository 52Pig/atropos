"""Unified ZT strategy — uses minute-level intraday stats for accurate backtest.

Minute data pre-computed by MinuteStatsCache from hs_quant_base_*.json.
Provides: intraday high/low, limit-up detection, buy range check (7-9.9%).

Pool variants:
  zt_2to3_over: 2连板后断板, price<40
  zt_1to2_over: 1板后断板
  zt_3to4_over: 3连板后断板, price<40
  mh_zt_1:     首次多头排列, price<30, break 7d high
  dx_zt:       超跌反弹双池 (simplified)
"""

import logging
from datetime import date as DateType, timedelta
from typing import Optional
import numpy as np

from .base import Strategy

logger = logging.getLogger(__name__)

POOL_CONFIGS = {
    "zt_2to3_over": {
        "price_cap": 40,
        "consec_limits": 2,
        "buy_rate_min": 0.07,
        "buy_rate_max": 0.099,
        "ma_spread_max": 0.12,
    },
    "zt_1to2_over": {
        "price_cap": 999,
        "consec_limits": 1,
        "buy_rate_min": 0.07,
        "buy_rate_max": 0.082,
        "ma_spread_max": 999,
    },
    "zt_3to4_over": {
        "price_cap": 40,
        "consec_limits": 3,
        "buy_rate_min": 0.07,
        "buy_rate_max": 0.082,
        "ma_spread_max": 0.12,
    },
    "mh_zt_1": {
        "price_cap": 30,
        "consec_limits": 0,
        "buy_rate_min": 0.07,
        "buy_rate_max": 0.099,
        "ma_spread_max": 0.12,
        "multi_head": True,
    },
    "dx_zt": {
        "price_cap": 40,
        "consec_limits": -1,
        "buy_rate_min": 0.07,
        "buy_rate_max": 0.082,
        "ma_spread_max": 999,
    },
}


class ZtStrategy(Strategy):
    """Limit-up strategy using minute intraday stats for accurate backtest."""

    def __init__(
        self,
        pool_type="zt_2to3_over",
        min_hold=2,
        max_hold=6,
        per_trade_value=4000,
        stop_loss=0.078,
        minute_stats=None,
        name="ZT",
    ):
        super().__init__(name=name)
        self.pool_type = pool_type
        self.min_hold = min_hold
        self.max_hold = max_hold
        self.per_trade_value = per_trade_value
        self.stop_loss = stop_loss
        self.cfg = POOL_CONFIGS.get(pool_type, POOL_CONFIGS["zt_2to3_over"])
        self._minute_stats = minute_stats
        self._entry_prices: dict[str, float] = {}
        self._entry_dates: dict[str, DateType] = {}
        self._trade_count: int = 0

    def on_init(self):
        logger.info(
            f"ZT[{self.pool_type}]: min={self.min_hold} max={self.max_hold} trade_value={self.per_trade_value:,.0f}"
        )

    def on_bar(self, timestamp: DateType):
        universe = self.get_universe()
        if len(universe) < 50:
            return

        current_positions = self.get_positions()
        prices = self.get_current_prices()
        pv = self.get_portfolio_value()
        min_stats = self._minute_stats.get_day_stats(timestamp) if self._minute_stats else {}

        # ---- Step 1: Sell checks ----
        for sym, pos in list(current_positions.items()):
            if pos.settled_quantity <= 0:
                continue
            price = prices.get(sym)
            if price is None:
                continue
            entry = self._entry_prices.get(sym, pos.avg_cost)
            entry_date = self._entry_dates.get(sym, timestamp)
            hold_days = (timestamp - entry_date).days if entry_date else 0
            ret = (price / entry - 1) if entry > 0 else 0
            ms = min_stats.get(sym, {})

            reason = None
            if ret < -self.stop_loss:
                reason = "stop_loss"
            elif ret > 0.08:
                reason = "take_profit"
            elif ms.get("hit_limit_up") and price < ms.get("prev_close", price) * 1.095:
                reason = "limit_up_break"  # Hit limit-up then dropped
            elif hold_days >= 5 and ret < 0.049:
                reason = "hold_exit"

            if reason:
                self.sell(sym, pos.settled_quantity)
                self._entry_prices.pop(sym, None)
                self._entry_dates.pop(sym, None)
                self._trade_count += 1

        # ---- Step 2: Select candidates from pool ----
        candidates = []
        for sym in universe:
            if sym.startswith("688") or sym in current_positions:
                continue
            ms = min_stats.get(sym, {})
            if not ms:
                continue

            # Must have been in buy range (7-9.9%) at some point during trade hours
            if not ms.get("in_buy_range"):
                continue

            # Check pool-specific conditions
            if not self._pass_pool_filter(sym, timestamp, ms):
                continue

            score = self._compute_score(sym, timestamp)
            if score is not None:
                candidates.append((sym, score))

        if not candidates:
            return

        candidates.sort(key=lambda x: x[1], reverse=True)

        # ---- Step 3: Buy ----
        num_current = len(current_positions)
        target_buys = max(0, self.min_hold - num_current)
        if target_buys == 0 and num_current < self.max_hold:
            all_prof = all(prices.get(s, 0) > pos.avg_cost for s, pos in current_positions.items())
            if all_prof:
                target_buys = 1
        if target_buys <= 0:
            return

        cash = self.get_cash()
        available = max(0, cash - pv * 0.05)
        lot_size = 100
        bought = 0

        for sym, score in candidates:
            if bought >= target_buys:
                break
            ms = min_stats.get(sym, {})
            price = ms.get("close", prices.get(sym, 0))
            if price <= 0:
                continue
            # Also require near-close still in valid range (not limit-up at close)
            if ms.get("hit_limit_up") and price >= ms.get("prev_close", price) * 1.095:
                continue

            qty = int(self.per_trade_value / price)
            qty = (qty // lot_size) * lot_size
            if qty <= 0:
                continue
            cost = qty * price * 1.005
            if cost > available:
                continue
            self.buy(sym, qty)
            self._entry_prices[sym] = price
            self._entry_dates[sym] = timestamp
            available -= cost
            bought += 1
            self._trade_count += 1

        if bought > 0:
            logger.info(
                f"ZT[{self.pool_type}] {timestamp}: candidates={len(candidates)} bought={bought}"
            )

    # ========== Pool Filter ==========

    def _pass_pool_filter(self, sym: str, timestamp: DateType, ms: dict) -> bool:
        """Check ETL is_target equivalent using intraday + daily data."""
        cfg = self.cfg
        close = ms.get("close", 0)
        if close <= 0 or close > cfg["price_cap"]:
            return False
        if ms.get("hit_limit_up"):
            return False  # Can't buy at limit-up

        n_limits = cfg.get("consec_limits", 2)
        if n_limits < 0:
            return True  # dx_zt: no limit-up pattern required

        if n_limits == 0:
            # mh_zt: multi-head alignment
            return self._check_multi_head(sym, timestamp, ms)

        # Check N连板断板 pattern from daily bars
        return self._check_consec_limits(sym, timestamp, n_limits)

    def _check_consec_limits(self, sym: str, timestamp: DateType, n_limits: int) -> bool:
        """Check if stock had N consecutive limit-ups then broke."""
        bars = self._get_bars(sym, timestamp, 40)
        if len(bars) < n_limits + 3:
            return False
        closes = np.array([b.close for b in bars])
        highs = np.array([b.high for b in bars])
        n = len(closes)

        def is_limit(idx):
            if n < 2 + idx:
                return False
            return highs[-(1 + idx)] >= closes[-(2 + idx)] * 1.095

        for days_ago in range(0, 21):
            if n < n_limits + days_ago + 2:
                break
            # Check N consecutive limit-ups ending at days_ago
            ok = True
            for i in range(n_limits):
                if not is_limit(days_ago + n_limits - 1 - i):
                    ok = False
                    break
            if not ok:
                continue
            # Day before first limit-up: NOT limit-up
            if is_limit(days_ago + n_limits):
                continue
            # Days after: no limit-up (broke)
            broke = True
            for d in range(days_ago):
                if is_limit(d):
                    broke = False
                    break
            if broke:
                return True
        return False

    def _check_multi_head(self, sym: str, timestamp: DateType, ms: dict) -> bool:
        """Check first-time multi-head alignment (MA5>MA10>MA20>MA30)."""
        bars = self._get_bars(sym, timestamp, 40)
        if len(bars) < 35:
            return False
        closes = np.array([b.close for b in bars])
        n = len(closes)

        def ma(w, off=0):
            if n < w + off:
                return 0
            s = -(w + off) if off > 0 else (None if off == 0 else -off)
            e = -off if off > 0 else None
            return float(np.mean(closes[s:e]))

        ma5, ma10, ma20, ma30 = ma(5), ma(10), ma(20), ma(30)
        multi_head = ma5 > ma10 > ma20 > ma30
        if not multi_head:
            return False

        # Check yesterday did NOT have multi-head (first time today)
        prev_ma5, prev_ma10, prev_ma20, prev_ma30 = ma(5, 1), ma(10, 1), ma(20, 1), ma(30, 1)
        prev_mh = prev_ma5 > prev_ma10 > prev_ma20 > prev_ma30
        if prev_mh:
            return False

        # All MAs rising from yesterday
        return (
            ma5 > prev_ma5
            and ma10 > prev_ma10
            and ma20 > prev_ma20
            and ma30 > prev_ma30
            and ms.get("close", 0) > ms.get("open", 0)
        )

    # ========== Scoring ==========

    def _compute_score(self, sym: str, timestamp: DateType) -> Optional[float]:
        bars = self._get_bars(sym, timestamp, 35)
        if len(bars) < 10:
            return None
        closes = [b.close for b in bars]
        ma5 = sum(closes[-5:]) / 5.0
        prev_ma5 = sum(closes[-6:-1]) / 5.0 if len(closes) >= 6 else ma5
        return (ma5 - prev_ma5) / prev_ma5 if prev_ma5 > 0 else 0.0

    def _get_bars(self, sym, timestamp, n):
        start = timestamp - timedelta(days=n * 3)
        bars_dict = self._data_source.get_bars([sym], start, timestamp)
        return bars_dict.get(sym, [])

    def on_end(self):
        logger.info(
            f"ZT[{self.pool_type}] finished. Positions: {len(self.get_positions())} Trades: {self._trade_count}"
        )
