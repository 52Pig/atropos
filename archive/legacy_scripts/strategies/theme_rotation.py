"""
MultiFactor + Theme Diversification
Take MultiFactor's proven factor ranking, enforce per-theme limits to prevent concentration.
No theme chasing — just diversification.
"""

import csv
import logging
import os
from collections import defaultdict
from datetime import timedelta
import numpy as np

from .base import Strategy

logger = logging.getLogger(__name__)

THEME_CSV = "D:/tool/dataset/kpl_all_sector_stocks_details.csv"


class ThemeRotationStrategy(Strategy):
    """MultiFactor ranking with theme diversification constraints."""

    def __init__(
        self,
        top_n: int = 20,
        max_per_theme: int = 2,
        rebalance_days: int = 5,
        max_position_pct: float = 0.04,
        sector_cap: float = 0.30,
        cash_buffer: float = 0.10,
        stop_loss_pct: float = 0.05,
        portfolio_dd_stop: float = 0.15,
        portfolio_dd_freeze: int = 10,
        name: str = "ThemeDiversified",
    ):
        super().__init__(name=name)
        self.top_n = top_n
        self.max_per_theme = max_per_theme
        self.rebalance_days = rebalance_days
        self.max_position_pct = max_position_pct
        self.sector_cap = sector_cap
        self.cash_buffer = cash_buffer
        self.stop_loss_pct = stop_loss_pct
        self.portfolio_dd_stop = portfolio_dd_stop
        self.portfolio_dd_freeze = portfolio_dd_freeze

        self.factor_weights = {"momentum": 0.35, "reversal": 0.20, "lowvol": 0.30, "turnover": 0.15}

        self._bar_cache = {}
        self._bar_dates = {}
        self._cache_loaded = False
        self._entry_prices = {}
        self._peak_nav = 0.0
        self._dd_frozen_until = None
        self._daily_loss_frozen = None
        self._days_since_rebalance = 999
        self._trades_today = 0
        self._prev_nav = None
        self._last_rebalance_date = None

        # Theme data: stock_code -> [theme_names]
        self._stock_themes = {}

    def on_init(self):
        logger.info(f"ThemeDiversified: top_n={self.top_n}, max_per_theme={self.max_per_theme}")

    def on_start(self):
        self._load_theme_data()
        self._preload_bars()
        self._last_rebalance_date = None
        self._days_since_rebalance = 999

    def _load_theme_data(self):
        if not os.path.exists(THEME_CSV):
            return
        with open(THEME_CSV, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                code = row.get("股票代码", "").strip()
                theme = row.get("题材名称", "").strip()
                if code and theme:
                    self._stock_themes.setdefault(code, []).append(theme)
        # Dedup
        for k in self._stock_themes:
            self._stock_themes[k] = list(set(self._stock_themes[k]))
        logger.info(f"Themes: {len(self._stock_themes)} stocks mapped")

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
        logger.info(f"Preloaded {count} stocks")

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
                    logger.warning(f"DD stop: {dd:.2%}, frozen until {self._dd_frozen_until}")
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

        # Daily loss circuit breaker: if single-day loss > 3%, freeze for 3 days
        if self._prev_nav is not None and self._prev_nav > 0:
            daily_loss = (pv - self._prev_nav) / self._prev_nav
            if daily_loss < -0.03:
                self._daily_loss_frozen = self._advance_days(timestamp, 3)
                self._go_to_cash(timestamp)
                logger.warning(f"Daily loss circuit breaker: {daily_loss:.2%}, frozen 3 days")
        self._prev_nav = pv
        if self._daily_loss_frozen is not None:
            if timestamp < self._daily_loss_frozen:
                for sym, pos in self.get_positions().items():
                    if pos.settled_quantity > 0 and sym not in self._sold_this_bar:
                        self.sell(sym, pos.settled_quantity)
                        self._sold_this_bar.add(sym)
                return
            self._daily_loss_frozen = None

        self._check_stop_loss(timestamp)
        self._days_since_rebalance += 1
        if self._days_since_rebalance < self.rebalance_days:
            return
        self._days_since_rebalance = 0

        # Market regime detection
        bull_market = self._market_bullish(timestamp)

        if not bull_market and not self._market_ok(timestamp):
            self._go_to_cash(timestamp)
            self._last_rebalance_date = timestamp
            return

        universe = self.get_universe()
        if len(universe) < self.top_n:
            return

        # Compute MultiFactor alpha
        alpha = self._compute_factor_alpha(timestamp, universe)
        if len(alpha) < self.top_n:
            return

        # Pure MultiFactor selection — NEVER change which stocks
        ranked = sorted(alpha, key=alpha.get, reverse=True)
        selected = ranked[: self.top_n]

        # Theme-aware weighting: reduce weight of stocks from over-represented themes
        theme_count = defaultdict(list)
        for s in selected:
            for t in self._stock_themes.get(s, ["_notheme"]):
                theme_count[t].append(s)
        base_w = (1.0 - self.cash_buffer) / len(selected)
        target_weights = {}
        for s in selected:
            themes = self._stock_themes.get(s, ["_notheme"])
            # Penalty: if any theme has >3 stocks, scale down
            max_overlap = max(len(theme_count[t]) for t in themes) if themes else 1
            scale = 1.0 if max_overlap <= self.max_per_theme else self.max_per_theme / max_overlap
            w = base_w * scale
            target_weights[s] = max(0.015, min(self.max_position_pct, w))

        # Renormalize
        wt = sum(target_weights.values())
        if wt > 0:
            target_weights = {
                s: w * (1.0 - self.cash_buffer) / wt for s, w in target_weights.items()
            }

        self._trades_today = 0
        self._rebalance(timestamp, target_weights)

        prices = self.get_current_prices()
        for sym in selected:
            if sym in prices and sym not in self._entry_prices:
                self._entry_prices[sym] = prices[sym]
        self._last_rebalance_date = timestamp

    # ========== Factor Alpha ==========

    def _compute_factor_alpha(self, timestamp, universe):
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

    # ========== Market Regime Detection ==========

    def _market_bullish(self, timestamp):
        """Strong bull: >55% above MA20 AND recent market return > 0."""
        if not self._cache_loaded:
            return False
        proxy = list(self._bar_cache.keys())[:60]
        if len(proxy) < 10:
            return False
        above_ma = 0
        rets = []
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
                above_ma += 1
            if closes[-6] > 0:
                rets.append(closes[-1] / closes[-6] - 1)
            total += 1
        if total < 10:
            return False
        breadth = above_ma / total
        avg_ret = np.mean(rets) if rets else 0
        return breadth >= 0.55 and avg_ret > 0.005  # Strong breadth + positive momentum

    def _market_ok(self, timestamp):
        """Market is OK (not bear): investable but not necessarily bull."""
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
        return total < 5 or above / total >= 0.40  # Slightly looser than original

    # ========== Theme Diversified Selection ==========

    def _theme_diversified_select(self, ranked, alpha):
        """In bull markets, enforce theme diversity on top-N selection."""
        selected = list(ranked[: self.top_n])
        for _ in range(3):
            theme_count = defaultdict(list)
            for s in selected:
                for t in self._stock_themes.get(s, ["_notheme"]):
                    theme_count[t].append(s)
            overflow = set()
            for t, stocks in theme_count.items():
                if len(stocks) > self.max_per_theme:
                    stocks_sorted = sorted(stocks, key=lambda s: alpha.get(s, 0), reverse=True)
                    overflow.update(stocks_sorted[self.max_per_theme :])
            if not overflow:
                break
            candidates = [s for s in ranked if s not in selected and s not in overflow]
            for old in overflow:
                if old in selected and candidates:
                    selected.remove(old)
                    selected.append(candidates.pop(0))
        return selected

    # ========== Helpers ==========

    def _market_healthy(self, timestamp):
        """Legacy method — now handled by _market_ok."""
        return self._market_ok(timestamp)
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
