"""DxMhV1V2Merge — exact ETL pipeline replication for daily backtest.

ETL pipeline (zero look-ahead):
  - Runs after D_close, uses D's data → generates pool_D.json
  - Strategy loads pool_D on D+1 morning → trades at D+1 close
  - Backtest: on bar T, use pool_{T-1} → execute at T close

Pool 1 (inv_ma_bt_52): small cap + recent drop + today bullish + vol up
Pool 2 (opt_rtrma):    small cap + vol declining 3d + MA5 decline + no limit-up

Scoring: MA5_rate*0.5 + MA10_rate*0.3 + MA20_rate*0.2 (multi-MA acceleration)
"""

import logging
from datetime import date as DateType, timedelta
from typing import Optional
import numpy as np

from .base import Strategy
from utils.calendar import AShareCalendar

logger = logging.getLogger(__name__)


class DxMhStrategy(Strategy):
    """Hermes DxMhV1V2Merge — exact ETL logic, zero look-ahead."""

    def __init__(
        self,
        min_hold: int = 20,
        max_hold: int = 30,
        per_trade_value: float = 35000,
        stop_loss: float = 0.05,
        hold_exit_days: int = 5,
        hold_exit_return: float = 0.049,
        portfolio_dd_stop: float = 0.15,
        dd_freeze_days: int = 10,
        name: str = "DxMh",
    ):
        super().__init__(name=name)
        self.min_hold = min_hold
        self.max_hold = max_hold
        self.per_trade_value = per_trade_value
        self.stop_loss = stop_loss
        self.hold_exit_days = hold_exit_days
        self.hold_exit_return = hold_exit_return
        self.portfolio_dd_stop = portfolio_dd_stop
        self.dd_freeze_days = dd_freeze_days
        self._entry_prices: dict[str, float] = {}
        self._entry_dates: dict[str, DateType] = {}
        self._trades_today: int = 0
        self._cal = AShareCalendar()
        self._pool_cache: dict[DateType, dict] = {}
        self._peak_nav: float = 0.0
        self._dd_frozen_until: Optional[DateType] = None
        # Bar cache for market timing
        self._bar_cache: dict[str, np.ndarray] = {}
        self._bar_dates: dict[str, list[DateType]] = {}
        self._cache_loaded: bool = False

    def on_start(self):
        self._preload_bars()

    def on_init(self):
        logger.info(
            f"DxMhStrategy v2: min={self.min_hold} max={self.max_hold} stop={self.stop_loss:.0%} dd_stop={self.portfolio_dd_stop:.0%}"
        )

    def on_bar(self, timestamp: DateType):
        universe = self.get_universe()
        if len(universe) < 50:
            return

        # ---- Portfolio DD stop ----
        pv = self.get_portfolio_value()
        if pv > self._peak_nav:
            self._peak_nav = pv
        if self._peak_nav > 0 and self.portfolio_dd_stop > 0:
            dd = (self._peak_nav - pv) / self._peak_nav
            if dd >= self.portfolio_dd_stop:
                if self._dd_frozen_until is None:
                    self._dd_frozen_until = timestamp + timedelta(days=self.dd_freeze_days)
                    self._go_to_cash()
                    logger.warning(f"DxMh DD STOP: {dd:.2%}, frozen until {self._dd_frozen_until}")
                return
        if self._dd_frozen_until is not None:
            if timestamp < self._dd_frozen_until:
                for sym, pos in self.get_positions().items():
                    if pos.settled_quantity > 0:
                        self.sell(sym, pos.settled_quantity)
                return
            self._dd_frozen_until = None
            self._peak_nav = pv

        # ---- Market timing ----
        if not self._market_healthy(timestamp):
            self._go_to_cash()
            return

        # ---- Use T-1 pool for T execution (zero look-ahead) ----
        pool_date = self._cal.prev_trading_day(timestamp)
        if pool_date is None:
            return

        current_positions = self.get_positions()
        prices = self.get_current_prices()

        # ---- Step 1: Sell checks ----
        for sym, pos in list(current_positions.items()):
            if pos.settled_quantity <= 0:
                continue
            price = prices.get(sym)
            if price is None:
                continue
            entry_price = self._entry_prices.get(sym, pos.avg_cost)
            entry_date = self._entry_dates.get(sym, timestamp)
            hold_days = (timestamp - entry_date).days if entry_date else 0
            ret = (price / entry_price - 1) if entry_price > 0 else 0

            sell_reason = None
            if ret < -self.stop_loss:
                sell_reason = "stop_loss"
            elif ret > 0.08:
                sell_reason = "take_profit"
            elif hold_days >= self.hold_exit_days and ret < self.hold_exit_return:
                sell_reason = "hold_exit"
            elif self._ma5_slope_decay(sym, timestamp, price):
                sell_reason = "ma5_decay"

            if sell_reason:
                self.sell(sym, pos.settled_quantity)
                self._entry_prices.pop(sym, None)
                self._entry_dates.pop(sym, None)
                self._trades_today += 1

        # ---- Step 2: Compute pool for pool_date (T-1) ----
        if pool_date not in self._pool_cache:
            self._pool_cache[pool_date] = self._build_pool(universe, pool_date)
        pool = self._pool_cache[pool_date]

        # Filter candidates not already held
        candidates = [
            (sym, f["score"])
            for sym, f in pool.items()
            if sym not in current_positions and not sym.startswith("688")
        ]
        if not candidates:
            return

        candidates.sort(key=lambda x: x[1], reverse=True)

        # ---- Step 3: Buy to fill ----
        num_current = len(current_positions)
        target_buys = 0
        if num_current < self.min_hold:
            target_buys = self.min_hold - num_current
        elif num_current < self.max_hold:
            all_profitable = all(
                prices.get(s, 0) > pos.avg_cost for s, pos in current_positions.items()
            )
            if all_profitable:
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
            price = prices.get(sym)
            if price is None or price <= 0:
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
            self._trades_today += 1

        if bought > 0:
            logger.info(
                f"DxMh {timestamp}: pool={len(pool)} candidates={len(candidates)} bought={bought} top={candidates[0][0]}:{candidates[0][1]:.4f}"
            )

    # ========== Pool Builder (exact ETL logic) ==========

    def _build_pool(self, universe: list[str], end_date: DateType) -> dict:
        """Build pool for a single date, exactly replicating ETL logic.

        Uses data up to end_date (inclusive). No look-ahead.
        Returns {sym: {ma5_rate, ma5, prev_ma5, is_target_p1, is_target_p2, ...}}
        """
        pool = {}
        for sym in universe:
            if sym.startswith("688"):
                continue
            f = self._extract_etl_features(sym, end_date)
            if f is None:
                continue
            p1 = self._is_target_pool1(f)
            p2 = self._is_target_pool2(f)
            if p1 or p2:
                pool[sym] = f
        return pool

    def _extract_etl_features(self, sym: str, end_date: DateType) -> Optional[dict]:
        """Extract features exactly as ETL does for a given end_date."""
        bars = self._get_bars(sym, end_date, 120)
        if len(bars) < 45:
            return None

        closes = np.array([b.close for b in bars], dtype=np.float64)
        opens = np.array([b.open for b in bars], dtype=np.float64)
        volumes = np.array([b.volume for b in bars], dtype=np.float64)

        n = len(closes)
        # ETL: uses min_days=40 tail
        recent_n = min(n, 40)
        rc = closes[-recent_n:]

        # MA5, MA10, MA20, MA30 (using recent_n rolling window, same as ETL)
        ma5 = float(np.mean(rc[-5:])) if len(rc) >= 5 else 0
        ma10 = float(np.mean(rc[-10:])) if len(rc) >= 10 else 0
        ma20 = float(np.mean(rc[-20:])) if len(rc) >= 20 else 0
        ma30 = float(np.mean(rc[-30:])) if len(rc) >= 30 else 0

        # ETL: rolling(window).mean() fills NaN at start, uses last valid
        # To compute last_Nd_k, we need MA5 at each recent day
        def ma5_at(offset):
            """MA5 at day -offset (0=today, 1=yesterday, etc)."""
            if n < 5 + offset:
                return None
            return float(np.mean(closes[-(5 + offset) : -(offset) if offset > 0 else None]))

        # MA5 slopes: last_Nd_k (ETL: (MA5_t - MA5_{t-1}) / MA5_{t-1})
        last_1d_k = self._k(ma5_at(0), ma5_at(1))
        last_2d_k = self._k(ma5_at(1), ma5_at(2))
        last_3d_k = self._k(ma5_at(2), ma5_at(3))
        last_4d_k = self._k(ma5_at(3), ma5_at(4))
        last_5d_k = self._k(ma5_at(4), ma5_at(5))
        last_6d_k = self._k(ma5_at(5), ma5_at(6))
        last_7d_k = self._k(ma5_at(6), ma5_at(7))
        last_8d_k = self._k(ma5_at(7), ma5_at(8))

        # Daily returns: (close[-offset] - close[-offset-1]) / close[-offset-1]
        def zf(offset):
            if n < 2 + offset:
                return 0.0
            return float((closes[-(1 + offset)] - closes[-(2 + offset)]) / closes[-(2 + offset)])

        last_1d_zf = zf(0)
        last_2d_zf = zf(1)
        last_3d_zf = zf(2)
        last_4d_zf = zf(3)
        last_5d_zf = zf(4)

        # ETL: is_last_3d_7d_zf_opt = (close[-2] - max_close[-8:-6]) / max_close[-8:-6]
        max_close_6_8 = np.max(closes[-8:-5]) if n >= 8 else closes[-2]
        is_last_3d_7d_zf_opt = (
            float((closes[-2] - max_close_6_8) / max_close_6_8) if max_close_6_8 > 0 else 0
        )

        # ETL: last_3d_open_zf = close[-2] - open[-2]
        last_3d_open_zf = float(closes[-2] - opens[-2]) if n >= 2 else 0

        # ETL: today_change = (close[-1] - close[-2]) / close[-2]
        today_change = (
            float((closes[-1] - closes[-2]) / closes[-2]) if n >= 2 and closes[-2] > 0 else 0
        )

        # Volume declining (ETL: volume[-1] < volume[-2] < volume[-3])
        vol_declining = (volumes[-1] < volumes[-2] < volumes[-3]) if n >= 3 else False

        # Limit-up check (ETL: exact match close == round(prev_close * 1.1, 2))
        up_limit_5d = False
        for i in range(1, min(6, n - 1)):
            prev = closes[-(i + 1)]
            cur = closes[-i]
            if prev > 0 and abs(cur - round(prev * 1.1, 2)) < 1e-6:
                up_limit_5d = True
                break

        # Market cap proxy
        circ_mv = float(closes[-1] * np.mean(volumes[-20:])) / 1e8 if n >= 20 else 999

        # Liquidity filter
        avg_amount = float(np.mean(volumes[-5:])) * closes[-1] if n >= 5 and closes[-1] > 0 else 0
        if avg_amount < 10_000_000:
            return None

        return {
            "sym": sym,
            "ma5": ma5,
            "ma10": ma10,
            "ma20": ma20,
            "ma30": ma30,
            "prev_ma5": ma5_at(1) or ma5,
            "ma5_rate": self._rate(ma5_at(0), ma5_at(1)),
            "ma10_rate": self._rate(ma10, self._ma_n(10, 1, closes, n)),
            "ma20_rate": self._rate(ma20, self._ma_n(20, 1, closes, n)),
            # Multi-dimensional reversal scoring
            "rsi_14": self._calc_rsi(closes, 14),
            "vol_spike": float(volumes[-1] / (np.mean(volumes[-6:-1]) + 1)) if n >= 6 else 1.0,
            "dist_from_low": float(
                (closes[-1] - np.min(closes[-20:]))
                / (np.max(closes[-20:]) - np.min(closes[-20:]) + 1e-10)
            )
            if n >= 20
            else 0.5,
            "consec_down": self._count_consec_down(closes),
            "score": (
                self._rate(ma5_at(0), ma5_at(1)) * 0.25  # MA5 acceleration
                + self._rate(ma10, self._ma_n(10, 1, closes, n)) * 0.15  # MA10 trend
                + (50 - self._calc_rsi(closes, 14)) / 50 * 0.20  # RSI oversold
                + min(self._safe_div(volumes[-1], np.mean(volumes[-6:-1])), 3.0)
                / 3.0
                * 0.15  # vol spike
                + (
                    1
                    - self._safe_div(
                        closes[-1] - np.min(closes[-20:]),
                        np.max(closes[-20:]) - np.min(closes[-20:]),
                    )
                )
                * 0.15  # near bottom
                + min(self._count_consec_down(closes), 5) / 5.0 * 0.10  # consecutive weakness
            )
            if n >= 20
            else 0.0,
            "last_1d_k": last_1d_k,
            "last_2d_k": last_2d_k,
            "last_3d_k": last_3d_k,
            "last_4d_k": last_4d_k,
            "last_5d_k": last_5d_k,
            "last_6d_k": last_6d_k,
            "last_7d_k": last_7d_k,
            "last_8d_k": last_8d_k,
            "last_1d_zf": last_1d_zf,
            "last_2d_zf": last_2d_zf,
            "last_3d_zf": last_3d_zf,
            "last_4d_zf": last_4d_zf,
            "last_5d_zf": last_5d_zf,
            "last_3d_open_zf": last_3d_open_zf,
            "is_last_3d_7d_zf_opt": is_last_3d_7d_zf_opt,
            "today_change": today_change,
            "close_today": closes[-1],
            "open_today": opens[-1],
            "volume_today": volumes[-1],
            "volume_yesterday": volumes[-2] if n >= 2 else 0,
            "vol_declining_3d": vol_declining,
            "up_limit_5d": up_limit_5d,
            "circ_mv": circ_mv,
        }

    def _k(self, curr, prev) -> float:
        if curr is None or prev is None or prev == 0:
            return 0.0
        return float((curr - prev) / prev)

    def _rate(self, curr, prev) -> float:
        if curr is None or prev is None or prev == 0:
            return 0.0
        return float((curr - prev) / prev)

    def _ma_n(self, window: int, offset: int, closes: np.ndarray, n: int) -> Optional[float]:
        """MA{window} at day -offset."""
        if n < window + offset:
            return None
        if offset > 0:
            return float(np.mean(closes[-(window + offset) : -offset]))
        return float(np.mean(closes[-window:]))

    def _calc_rsi(self, closes: np.ndarray, period: int = 14) -> float:
        if len(closes) < period + 1:
            return 50.0
        deltas = np.diff(closes[-(period + 1) :])
        gains = np.sum(deltas[deltas > 0]) if np.any(deltas > 0) else 0
        losses = -np.sum(deltas[deltas < 0]) if np.any(deltas < 0) else 1e-10
        rs = gains / losses if losses > 0 else 100
        return float(100.0 - 100.0 / (1.0 + rs))

    def _safe_div(self, a, b) -> float:
        return float(a / b) if b != 0 else 0.0

    def _count_consec_down(self, closes: np.ndarray) -> int:
        count = 0
        for i in range(2, min(len(closes), 10)):
            if closes[-i] < closes[-(i + 1)]:
                count += 1
            else:
                break
        return count

    # ========== is_target from ETL (exact) ==========

    def _is_target_pool1(self, f: dict) -> bool:
        """inv_ma_bt_52 is_target (exact ETL lines 277-284)."""
        return (
            f["circ_mv"] < 500
            and f["last_3d_zf"] != 0
            and f["last_3d_open_zf"] < 0
            and f["is_last_3d_7d_zf_opt"] < -0.05
            and (0 <= f["close_today"] - f["open_today"])
            and -0.0056 <= f["today_change"] < 0.06
            and f["volume_today"] > f["volume_yesterday"]
        )

    def _is_target_pool2(self, f: dict) -> bool:
        """opt_rtrma is_t3 (exact ETL lines 274-290)."""
        return (
            f["circ_mv"] < 490
            and f["last_1d_zf"] < 0.06
            and f["last_2d_zf"] < 0.06
            and f["vol_declining_3d"]
            and not f["up_limit_5d"]
            and f["last_1d_k"] < -0.015
            and f["last_1d_k"] < 0
            and f["last_2d_k"] < 0
            and f["last_3d_k"] < 0
            and (
                f["last_1d_k"] < -0.015
                or f["last_2d_k"] < -0.03
                or f["last_3d_k"] < -0.03
                or f["last_4d_k"] < -0.03
                or f["last_5d_k"] < -0.03
            )
        )

    # ========== Sell Signals (from strategy code) ==========

    def _ma5_slope_decay(self, sym: str, timestamp: DateType, current_price: float) -> bool:
        bars = self._get_bars(sym, timestamp, 40)
        if len(bars) < 38:
            return False
        closes = [b.close for b in bars]
        closes.append(current_price)

        def ma5_at(idx):
            return sum(closes[idx - 5 : idx]) / 5.0 if idx >= 5 else 0

        n = len(closes)
        ma5_t, ma5_t1 = ma5_at(n), ma5_at(n - 1)
        ma5_t2, ma5_t3 = ma5_at(n - 2), ma5_at(n - 3)
        if ma5_t1 <= 0 or ma5_t2 <= 0:
            return False

        curr_k = (ma5_t - ma5_t1) / ma5_t1
        last1d_k = (ma5_t1 - ma5_t2) / ma5_t2
        last2d_k = (ma5_t2 - ma5_t3) / ma5_t3 if ma5_t3 > 0 else 0
        ma5_k = (curr_k - last1d_k) / (last1d_k + 1e-5)
        last_1d_ma5_k = (last1d_k - last2d_k) / (last2d_k + 1e-5)
        return last_1d_ma5_k > 0 and ma5_k > 0 and ma5_k < 0.5399

    def _get_bars(self, sym: str, timestamp: DateType, n: int) -> list:
        start = timestamp - timedelta(days=n * 3)
        bars_dict = self._data_source.get_bars([sym], start, timestamp)
        return bars_dict.get(sym, [])

    # ========== Risk Controls ==========

    def _go_to_cash(self):
        for sym, pos in self.get_positions().items():
            if pos.settled_quantity > 0:
                self.sell(sym, pos.settled_quantity)

    def _market_healthy(self, timestamp: DateType) -> bool:
        """Market timing: >50% proxy stocks above MA20."""
        if not self._cache_loaded:
            return True
        proxy = list(self._bar_cache.keys())[:50]
        above = 0
        total = 0
        for sym in proxy:
            data = self._bar_cache.get(sym)
            dates = self._bar_dates.get(sym, [])
            if data is None or len(data) < 22:
                continue
            idx = self._date_index(dates, timestamp)
            if idx is None or idx < 22:
                continue
            closes = data[:idx, 0]
            if len(closes) < 22:
                continue
            ma20 = np.mean(closes[-20:])
            if closes[-1] > ma20:
                above += 1
            total += 1
        return total < 5 or above / total >= 0.5

    def _preload_bars(self):
        if self._data_source is None:
            return
        universe = self._data_source.available_symbols()
        start = self._config.start_date - timedelta(days=120)
        end = self._config.end_date
        count = 0
        for sym in universe:
            bars = self._data_source.get_bars([sym], start, end).get(sym, [])
            if len(bars) < 30:
                continue
            self._bar_cache[sym] = np.column_stack(
                [
                    np.array([b.close for b in bars], dtype=np.float64),
                    np.array([b.volume for b in bars], dtype=np.float64),
                ]
            )
            self._bar_dates[sym] = [b.date for b in bars]
            count += 1
        self._cache_loaded = True
        logger.info(f"DxMh preloaded {count} stocks")

    def _date_index(self, dates: list, target: DateType) -> Optional[int]:
        lo, hi = 0, len(dates) - 1
        result = None
        while lo <= hi:
            mid = (lo + hi) // 2
            if dates[mid] <= target:
                result = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return result

    def on_end(self):
        logger.info(f"DxMhStrategy finished. Positions: {len(self.get_positions())}")
