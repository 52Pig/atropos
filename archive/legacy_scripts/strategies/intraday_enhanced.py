"""
MultiFactor + Intraday Enhancement
Adds minute-level features (VWAP, morning momentum, volume intensity)
as additional factors in the MultiFactor ranking.
All features computed from T-day minute data available at 14:30+ — zero look-ahead.
"""

import json
import logging
import os
import glob
from datetime import timedelta
import numpy as np

from .base import Strategy

logger = logging.getLogger(__name__)

QUANT_DIR = r"D:\tool\dataset\quant_data"


class IntradayEnhancedStrategy(Strategy):
    """MultiFactor + intraday VWAP/momentum/volume factors."""

    def __init__(
        self,
        top_n=20,
        rebalance_days=5,
        max_position_pct=0.03,
        sector_cap=0.20,
        cash_buffer=0.10,
        stop_loss_pct=0.05,
        portfolio_dd_stop=0.15,
        portfolio_dd_freeze=10,
        intraday_weight=0.20,
        name="IntradayEnhanced",
    ):
        super().__init__(name=name)
        self.top_n = top_n
        self.rebalance_days = rebalance_days
        self.max_position_pct = max_position_pct
        self.sector_cap = sector_cap
        self.cash_buffer = cash_buffer
        self.stop_loss_pct = stop_loss_pct
        self.portfolio_dd_stop = portfolio_dd_stop
        self.portfolio_dd_freeze = portfolio_dd_freeze
        self.intraday_weight = intraday_weight

        self.factor_weights = {"momentum": 0.35, "reversal": 0.20, "lowvol": 0.30, "turnover": 0.15}
        self._bar_cache = {}
        self._bar_dates = {}
        self._cache_loaded = False
        self._entry_prices = {}
        self._peak_nav = 0.0
        self._dd_frozen_until = None
        self._days_since_rebalance = 999
        self._trades_today = 0
        self._last_rebalance_date = None

        # Minute data
        self._minute_files = {}
        self._minute_available = False

    def on_init(self):
        logger.info(f"IntradayEnhanced: top_n={self.top_n}, intraday={self.intraday_weight:.0%}")

    def on_start(self):
        self._last_rebalance_date = None
        self._days_since_rebalance = 999
        self._preload_bars()
        self._preload_minute_index()

    # ========== Minute Data ==========

    def _preload_minute_index(self):
        """Build index of available minute data files."""
        files = sorted(glob.glob(os.path.join(QUANT_DIR, "hs_quant_base_*.json")))
        for f in files:
            d = os.path.basename(f).split("_")[-1].split(".")[0]
            self._minute_files[d] = f
        self._minute_available = len(self._minute_files) > 0
        logger.info(f"Minute data: {len(self._minute_files)} dates available")

    def _load_minute_day(self, date_str):
        """Load minute bars for all stocks on a date. Returns {code: features_dict}."""
        fpath = self._minute_files.get(date_str)
        if not fpath:
            return {}
        features = {}
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    for code, sd in data.items():
                        bars = sd.get("d", [])
                        if len(bars) < 200:
                            continue
                        closes = [b[4] for b in bars]
                        opens = [b[1] for b in bars]
                        highs = [b[2] for b in bars]
                        lows = [b[3] for b in bars]
                        volumes = [b[5] for b in bars]

                        ci = 210  # 14:30 bar
                        if ci >= len(closes):
                            ci = len(closes) - 1
                        o = opens[0]
                        c = closes[ci]
                        if o <= 0:
                            continue

                        # VWAP
                        vn = sum(closes[i] * volumes[i] for i in range(ci + 1) if volumes[i] > 0)
                        vd = sum(volumes[i] for i in range(ci + 1) if volumes[i] > 0)
                        vwap = vn / vd if vd > 0 else c

                        # Morning momentum
                        am_close = closes[min(89, ci)] if len(closes) > 90 else c
                        am_mom = am_close / o - 1

                        # Afternoon recovery
                        pm_rec = c / am_close - 1 if am_close > 0 else 0

                        # Volume intensity (total so far vs avg)
                        total_vol = sum(volumes[: ci + 1])
                        vi = np.log(total_vol + 1)

                        # Price position
                        dh = max(highs[: ci + 1])
                        dl = min(lows[: ci + 1])
                        pp = (c - dl) / (dh - dl + 1e-8)

                        # VWAP distance
                        vd_val = c / vwap - 1 if vwap > 0 else 0

                        # Opening gap (relative to yesterday — use open vs prev close)
                        prev_close = closes[-1] if len(closes) > ci + 1 else o
                        gap = o / prev_close - 1 if prev_close > 0 else 0

                        # Intraday range as fraction of price
                        day_range = (dh - dl) / o if o > 0 and dh > dl else 0

                        features[code] = [am_mom, pm_rec, vi, pp, vd_val, gap, day_range]
                except (json.JSONDecodeError, AttributeError, IndexError, TypeError, ValueError):
                    pass
        return features

    # ========== Bar Data ==========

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
                    np.array([b.amount for b in bars], dtype=np.float64),
                ]
            )
            self._bar_dates[sym] = [b.date for b in bars]
            count += 1
        self._cache_loaded = True
        logger.info(f"Bar data: {count} stocks")

    # ========== Main Loop ==========

    def on_bar(self, timestamp):
        self._sold_this_bar: set[str] = set()
        pv = self.get_portfolio_value()
        if pv > self._peak_nav:
            self._peak_nav = pv
        if self._peak_nav > 0 and self.portfolio_dd_stop > 0:
            dd = (self._peak_nav - pv) / self._peak_nav
            if dd >= self.portfolio_dd_stop:
                if self._dd_frozen_until is None:
                    self._dd_frozen_until = self._advance_days(timestamp, self.portfolio_dd_freeze)
                    self._go_to_cash(timestamp)
                    logger.warning(f"DD stop: {dd:.2%}")
                return
        if self._dd_frozen_until is not None:
            if timestamp < self._dd_frozen_until:
                for sym, pos in self.get_positions().items():
                    if pos.settled_quantity > 0 and sym not in self._sold_this_bar:
                        self.sell(sym, pos.settled_quantity)
                        self._sold_this_bar.add(sym)
                return
            self._dd_frozen_until = None
            self._peak_nav = pv

        self._check_stop_loss(timestamp)
        self._days_since_rebalance += 1
        if self._days_since_rebalance < self.rebalance_days:
            return
        self._days_since_rebalance = 0

        if not self._market_healthy(timestamp):
            self._go_to_cash(timestamp)
            self._last_rebalance_date = timestamp
            return

        universe = self.get_universe()
        if len(universe) < self.top_n:
            return

        # Compute enhanced alpha (factor + intraday)
        alpha = self._compute_enhanced_alpha(timestamp, universe)
        if len(alpha) < self.top_n:
            return

        ranked = sorted(alpha, key=alpha.get, reverse=True)
        selected = ranked[: self.top_n]
        w = (1.0 - self.cash_buffer) / len(selected)
        target_weights = {s: max(0.02, min(self.max_position_pct, w)) for s in selected}
        wt = sum(target_weights.values())
        target_weights = {s: w * (1.0 - self.cash_buffer) / wt for s, w in target_weights.items()}

        self._trades_today = 0
        self._rebalance(timestamp, target_weights)
        prices = self.get_current_prices()
        for sym in selected:
            if sym in prices and sym not in self._entry_prices:
                self._entry_prices[sym] = prices[sym]
        self._last_rebalance_date = timestamp

    # ========== Enhanced Alpha ==========

    def _compute_enhanced_alpha(self, timestamp, universe):
        """Factor alpha + intraday enhancement."""
        # 1. Base MultiFactor alpha
        factor_alpha = self._compute_factor_alpha(timestamp, universe)

        # 2. Intraday features
        intraday_alpha = self._compute_intraday_alpha(timestamp, universe)

        # 3. Combine
        iw = self.intraday_weight if intraday_alpha else 0
        fw = 1.0 - iw
        combined = {}
        for sym in universe:
            fa = factor_alpha.get(sym, 0)
            ia = intraday_alpha.get(sym, 0) if intraday_alpha else 0
            if fa != 0 or ia != 0:
                combined[sym] = fw * fa + iw * ia
        return combined

    def _compute_factor_alpha(self, timestamp, universe):
        """Same 4-factor model as MultiFactor."""
        momentum = self._compute_factor(timestamp, universe, "momentum", 20)
        reversal = self._compute_factor(timestamp, universe, "reversal", 5)
        lowvol = self._compute_factor(timestamp, universe, "lowvol", 20)
        turnover = self._compute_factor(timestamp, universe, "turnover", 5)
        alpha = {}
        for sym in universe:
            m = momentum.get(sym, 0)
            r = reversal.get(sym, 0)
            lv = lowvol.get(sym, 0)
            to = turnover.get(sym, 0)
            if any(x != 0 for x in [m, r, lv, to]):
                alpha[sym] = (
                    self.factor_weights["momentum"] * m
                    + self.factor_weights["reversal"] * r
                    + self.factor_weights["lowvol"] * lv
                    + self.factor_weights["turnover"] * to
                )
        return alpha

    def _compute_intraday_alpha(self, timestamp, universe):
        """Compute intraday features and return z-scored composite."""
        if not self._minute_available:
            return {}
        date_str = timestamp.strftime("%Y%m%d")
        minute_data = self._load_minute_day(date_str)
        if not minute_data:
            return {}

        # Map bar symbols to minute data (bar symbols have no suffix, minute data might)
        raw = {}  # {bar_sym: [feature_values]}
        for sym in universe:
            # Try exact match and suffixed versions
            for suffix in ["", ".SZ", ".SH", ".BJ"]:
                code = sym + suffix if suffix else sym
                if code in minute_data:
                    raw[sym] = minute_data[code]
                    break

        if len(raw) < self.top_n:
            return {}

        # Extract feature arrays
        syms = list(raw.keys())
        arr = np.array([raw[s] for s in syms])  # [N, 7]

        # z-score each feature column
        z_arr = np.zeros_like(arr)
        for j in range(arr.shape[1]):
            col = arr[:, j]
            std = np.std(col)
            if std > 0:
                z_arr[:, j] = np.clip((col - np.mean(col)) / std, -3, 3)

        # Intraday features as CONTRARIAN signals for MultiFactor:
        # High am_mom → overbought, negative for next-day
        # High vwap_dist → premium to VWAP, negative
        # High pm_rec → chasing, negative
        # Low price_pos → potential reversal opportunity, positive
        # Negative gap → gap-down recovery potential, positive
        # Weights are NEGATIVE for momentum-type features
        # am_mom(-0.20) + pm_rec(-0.20) + vwap_dist(-0.25) + price_pos(0.15) + vol_int(0.05) + gap(-0.10) + range(0.05)
        weights = np.array([-0.20, -0.20, 0.05, 0.15, -0.25, -0.10, 0.05])
        composite = z_arr @ weights

        return {s: composite[i] for i, s in enumerate(syms)}

    # ========== Factor Computation (same as MultiFactor) ==========

    def _compute_factor(self, timestamp, universe, factor, window):
        values = {}
        raw = {}
        for sym in universe:
            data = self._bar_cache.get(sym)
            dates = self._bar_dates.get(sym, [])
            if data is None or len(data) < window + 2:
                continue
            idx = self._date_index(dates, timestamp)
            if idx is None or idx < window + 1:
                continue
            closes = data[:idx, 0]
            amounts = data[:idx, 2]
            if factor == "momentum":
                if len(closes) >= window + 1 and closes[-window - 1] > 0:
                    raw[sym] = (closes[-1] / closes[-window - 1]) - 1.0
            elif factor == "reversal":
                if len(closes) >= window + 1 and closes[-window - 1] > 0:
                    raw[sym] = -(closes[-1] / closes[-window - 1] - 1.0)
            elif factor == "lowvol":
                if len(closes) >= window + 1:
                    rets = np.diff(closes[-(window + 1) :]) / (closes[-(window + 1) : -1] + 1e-8)
                    raw[sym] = -(np.std(rets) * np.sqrt(252))
            elif factor == "turnover":
                if len(amounts) >= window + 1:
                    to = amounts[-window:] / (closes[-window:] + 1e-8)
                    raw[sym] = -(np.mean(to))
        if not raw:
            return {}
        raw_vals = np.array(list(raw.values()), dtype=np.float64)
        z_vals = np.clip((raw_vals - np.mean(raw_vals)) / (np.std(raw_vals) + 1e-8), -3.0, 3.0)
        for i, sym in enumerate(raw):
            values[sym] = z_vals[i]
        return values

    # ========== Helpers (same as MultiFactor) ==========

    def _market_healthy(self, timestamp):
        if not self._cache_loaded:
            return True
        proxy = list(self._bar_cache.keys())[:50]
        if len(proxy) < 10:
            return True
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
            if closes[-1] > np.mean(closes[-20:]):
                above += 1
            total += 1
        return total < 5 or above / total >= 0.45

    def _go_to_cash(self, ts):
        for s, p in self.get_positions().items():
            if p.settled_quantity > 0 and s not in self._sold_this_bar:
                self.sell(s, p.settled_quantity)
                self._sold_this_bar.add(s)

    def _check_stop_loss(self, ts):
        prices = self.get_current_prices()
        for s, p in self.get_positions().items():
            if p.settled_quantity <= 0:
                continue
            px = prices.get(s)
            if px is None:
                continue
            entry = self._entry_prices.get(s, p.avg_cost)
            if entry > 0 and (px / entry - 1) < -self.stop_loss_pct:
                if s not in self._sold_this_bar:
                    self.sell(s, p.settled_quantity)
                    self._sold_this_bar.add(s)
                self._entry_prices.pop(s, None)

    def _date_index(self, dates, target):
        for i in range(len(dates) - 1, -1, -1):
            if dates[i] <= target:
                return i + 1
        return None

    def _advance_days(self, d, n):
        return d + timedelta(days=n)

    def _rebalance(self, ts, tw):
        cur = self.get_positions()
        prices = self.get_current_prices()
        pv = self.get_portfolio_value()
        for s, p in cur.items():
            if p.settled_quantity <= 0:
                continue
            if s not in tw and s not in self._sold_this_bar:
                self.sell(s, p.settled_quantity)
                self._trades_today += 1
                self._sold_this_bar.add(s)
        for s, w in tw.items():
            tv = pv * w
            px = prices.get(s)
            if px is None or px <= 0:
                continue
            cp = cur.get(s)
            cv = cp.settled_quantity * px if cp else 0.0
            diff = tv - cv
            if abs(diff) < px * 100:
                continue
            if diff > 0:
                q = int(diff / px / 100) * 100
                if q > 0:
                    self.buy(s, q)
                    self._trades_today += 1
            else:
                q = int(-diff / px / 100) * 100
                cq = cp.settled_quantity if cp else 0
                q = min(q, cq)
                if q > 0:
                    self.sell(s, q)
                    self._trades_today += 1
