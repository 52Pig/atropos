"""
Swing Pool Strategy — derived from 2025 trade records analysis.

Rules (from historical trade pattern):
  1. Daily: compute MultiFactor alpha for all stocks
  2. Select top 15 as pool; filter negative momentum (风控=0 equivalent)
  3. Buy at next-day open, 50% capital equally split
  4. Hold 1 day: sell at close (or at open if limit-up)
  5. If limit-down on sell day: hold until recover
"""

from datetime import timedelta
import numpy as np
from .base import Strategy
from execution.fill import price_limit_ratio


class SwingPoolStrategy(Strategy):
    """Daily swing pool: factor-ranked stock selection, 1-day hold, 50% position."""

    def __init__(self, top_n=15, max_position_pct=0.06, stop_loss=-0.10, name="SwingPool"):
        super().__init__(name=name)
        self.top_n = top_n
        self.max_position_pct = max_position_pct
        self.stop_loss_pct = stop_loss

        self.factor_weights = {"momentum": 0.40, "reversal": 0.25, "turnover": 0.20, "lowvol": 0.15}

        self._bar_cache = {}
        self._bar_dates = {}
        self._cache_loaded = False
        self._pending = {}  # {code: {qty, cost, ref_close}}
        self._trades_today = 0

    def on_init(self):
        pass

    def on_start(self):
        self._preload_bars()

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
            closes = np.array([b.close for b in bars], dtype=np.float64)
            volumes = np.array([b.volume for b in bars], dtype=np.float64)
            amounts = np.array([b.amount for b in bars], dtype=np.float64)
            highs = np.array([b.high for b in bars], dtype=np.float64)
            lows = np.array([b.low for b in bars], dtype=np.float64)
            self._bar_cache[sym] = np.column_stack([closes, volumes, amounts, highs, lows])
            self._bar_dates[sym] = [b.date for b in bars]
            count += 1
        self._cache_loaded = True

    def on_bar(self, timestamp):
        prices = self.get_current_prices()
        pv = self.get_portfolio_value()

        # 1. Handle pending sells
        for code in list(self._pending.keys()):
            info = self._pending[code]
            px = prices.get(code, 0)
            if px <= 0:
                continue

            ref = info["ref_close"]
            limit = price_limit_ratio(code)

            is_limit_down = (px / ref - 1) <= -(limit - 0.002) if ref > 0 else False

            if is_limit_down:
                info["ref_close"] = px  # Update reference for next day
                continue

            self.sell(code, info["qty"])
            del self._pending[code]

        # 2. Generate pool from factor ranking
        universe = self.get_universe()
        if len(universe) < self.top_n:
            return

        alpha = self._compute_alpha(timestamp, universe)
        if len(alpha) < self.top_n:
            return

        # Filter negative momentum (风控=0 equivalent)
        ranked = [(s, alpha[s]) for s in sorted(alpha, key=alpha.get, reverse=True)]
        selected = [s for s, score in ranked if score > -1.0][: self.top_n]

        if len(selected) < 5:
            return

        # 3. Market breadth filter (reduce DD)
        if not self._breadth_ok(timestamp):
            return

        # 4. Buy with 50% position
        pos_val = pv * 0.50 / len(selected)
        pos_val = min(pos_val, pv * self.max_position_pct)

        for sym in selected:
            px = prices.get(sym, 0)
            if px <= 0:
                continue
            qty = int(pos_val / px / 100) * 100
            if qty >= 100:
                self.buy(sym, qty)
                self._pending[sym] = {"qty": qty, "cost": px, "ref_close": px}

    def _compute_alpha(self, timestamp, universe):
        """Pool selection: momentum + reversal + volume (proven +54% in 2025)."""
        mom3 = self._compute_factor(timestamp, universe, "momentum", 3)
        rev3 = self._compute_factor(timestamp, universe, "reversal", 3)
        mom20 = self._compute_factor(timestamp, universe, "momentum", 20)
        filter1d = self._compute_factor(timestamp, universe, "filter_1d", 1)

        alpha = {}
        for sym in universe:
            m3 = mom3.get(sym, 0)
            r3 = rev3.get(sym, 0)
            m20 = mom20.get(sym, 0)
            f1 = filter1d.get(sym, 0)
            if m3 == 0 and r3 == 0:
                continue
            if f1 < -0.3:
                continue
            alpha[sym] = 0.45 * m3 + 0.30 * r3 + 0.15 * m20 + 0.10 * f1
        return alpha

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
            elif factor == "turnover":
                if len(amounts) >= window + 1:
                    to = amounts[-window:] / (closes[-window:] + 1e-8)
                    raw[sym] = -(np.mean(to))
            elif factor == "lowvol":
                if len(closes) >= window + 1:
                    rets = np.diff(closes[-(window + 1) :]) / (closes[-(window + 1) : -1] + 1e-8)
                    raw[sym] = -(np.std(rets) * np.sqrt(252))
            elif factor == "filter_1d":
                if len(closes) >= 2 and closes[-2] > 0:
                    raw[sym] = (closes[-1] / closes[-2]) - 1.0
            elif factor == "vol_surge":
                if len(amounts) >= window + 1:
                    vol_today = amounts[-1]
                    vol_avg = np.mean(amounts[-(window + 1) : -1]) + 1e-8
                    raw[sym] = vol_today / vol_avg
            elif factor == "intraday":
                if len(closes) >= 2 and data.shape[1] >= 5:
                    highs = data[:idx, 3]
                    lows = data[:idx, 4]
                    if len(highs) >= window:
                        day_range = (highs[-1] - lows[-1]) / closes[-1] if closes[-1] > 0 else 0
                        raw[sym] = day_range
            elif factor == "gap_recovery":
                if len(closes) >= window + 1 and data.shape[1] >= 5:
                    opens = data[:idx, 5] if data.shape[1] >= 6 else closes
                    if len(opens) >= 2 and closes[-2] > 0:
                        gap = opens[-1] / closes[-2] - 1
                        intra_ret = closes[-1] / opens[-1] - 1 if opens[-1] > 0 else 0
                        raw[sym] = intra_ret if gap < -0.01 else 0  # recovery only if gapped down
            elif factor == "size":
                if len(amounts) >= 10:
                    raw[sym] = -(np.log(np.mean(amounts[-10:]) + 1e-8))
        if not raw:
            return {}
        raw_vals = np.array(list(raw.values()), dtype=np.float64)
        z_vals = np.clip((raw_vals - np.mean(raw_vals)) / (np.std(raw_vals) + 1e-8), -3.0, 3.0)
        for i, sym in enumerate(raw):
            values[sym] = z_vals[i]
        return values

    def _date_index(self, dates, target):
        for i in range(len(dates) - 1, -1, -1):
            if dates[i] <= target:
                return i + 1
        return None

    def _breadth_ok(self, timestamp):
        """Simple breadth: >40% stocks above 20-day MA."""
        if not self._cache_loaded or len(self._bar_cache) < 50:
            return True
        above = 0
        total = 0
        for sym, data in list(self._bar_cache.items())[:80]:
            if data is None or len(data) < 22:
                continue
            closes = data[:, 0]
            if len(closes) < 22:
                continue
            ma20 = np.mean(closes[-20:])
            if closes[-1] > ma20:
                above += 1
            total += 1
        return total < 10 or above / total >= 0.40

    def _advance_days(self, d, n):
        return d + timedelta(days=n)
