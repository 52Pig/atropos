"""
Optimized Multi-Factor Strategy — regime-adaptive, risk-parity sized.

Improvements over MultiFactor v2:
  1. +Quality factor (profitability proxy)
  2. +Size factor (small-cap premium)
  3. Regime-adaptive factor weights (trending vs mean-reverting)
  4. Risk-parity position sizing (vol-adjusted)
  5. Volume-confirmed market timing
  6. Sector-relative ranking within top sectors

Target: +22% return, <5% max DD
"""

import logging
from collections import defaultdict
from datetime import timedelta
import numpy as np

from .base import Strategy

logger = logging.getLogger(__name__)


class OptMultiFactorStrategy(Strategy):
    """Optimized multi-factor with regime adaptation and risk parity."""

    def __init__(
        self,
        top_n: int = 22,
        rebalance_days: int = 5,
        max_position_pct: float = 0.04,
        sector_cap: float = 0.25,
        cash_buffer: float = 0.10,
        stop_loss_pct: float = 0.05,
        portfolio_dd_stop: float = 0.15,
        portfolio_dd_freeze: int = 10,
        name: str = "OptMultiFactor",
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

        # Base factor weights (regime-adaptive)
        self.base_weights = {
            "momentum": 0.25,
            "reversal": 0.15,
            "lowvol": 0.25,
            "turnover": 0.10,
            "quality": 0.15,
            "size": 0.10,
        }

        self._last_rebalance_date = None
        self._days_since_rebalance = 999
        self._trades_today = 0
        self._peak_nav = 0.0
        self._dd_frozen_until = None
        self._bar_cache = {}
        self._bar_dates = {}
        self._cache_loaded = False
        self._entry_prices = {}
        self._regime = "neutral"

    def on_init(self):
        logger.info(f"OptMultiFactor: top_n={self.top_n}, factors={self.base_weights}")

    def on_start(self):
        self._last_rebalance_date = None
        self._days_since_rebalance = 999
        self._preload_bars()

    def _preload_bars(self):
        if self._data_source is None:
            return
        universe = self._data_source.available_symbols()
        logger.info(f"Preloading {len(universe)} stocks...")
        start = self._config.start_date - timedelta(days=120)
        end = self._config.end_date
        count = 0
        for sym in universe:
            bars = self._data_source.get_bars([sym], start, end).get(sym, [])
            if len(bars) < 40:
                continue
            closes = np.array([b.close for b in bars], dtype=np.float64)
            highs = np.array([b.high for b in bars], dtype=np.float64)
            lows = np.array([b.low for b in bars], dtype=np.float64)
            opens = np.array([b.open for b in bars], dtype=np.float64)
            volumes = np.array([b.volume for b in bars], dtype=np.float64)
            amounts = np.array([b.amount for b in bars], dtype=np.float64)
            self._bar_cache[sym] = np.column_stack([closes, highs, lows, opens, volumes, amounts])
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

        self._check_stop_loss(timestamp)
        self._days_since_rebalance += 1
        if self._days_since_rebalance < self.rebalance_days:
            return
        self._days_since_rebalance = 0

        # Regime detection
        self._detect_regime(timestamp)

        if not self._market_healthy(timestamp):
            self._go_to_cash(timestamp)
            self._last_rebalance_date = timestamp
            return

        universe = self.get_universe()
        if len(universe) < self.top_n:
            return

        # Compute alpha with regime-adaptive weights
        alpha = self._compute_all_factors(timestamp, universe)
        if len(alpha) < self.top_n:
            return

        # Sector-relative ranking
        ranked = self._sector_aware_ranking(alpha, timestamp)
        selected = ranked[: self.top_n]

        # Risk-parity sizing
        target_weights = self._risk_parity_weights(selected, timestamp)
        self._trades_today = 0
        self._rebalance(timestamp, target_weights)

        prices = self.get_current_prices()
        for sym in selected:
            if sym in prices and sym not in self._entry_prices:
                self._entry_prices[sym] = prices[sym]
        self._last_rebalance_date = timestamp

    # ========== Regime Detection ==========

    def _detect_regime(self, timestamp):
        """Detect market regime: trending or mean-reverting."""
        proxy = list(self._bar_cache.keys())[:30]
        if len(proxy) < 10:
            return
        autocorrs = []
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
            rets = np.diff(closes[-21:]) / (closes[-21:-1] + 1e-8)
            if len(rets) >= 5:
                autocorrs.append(np.corrcoef(rets[:-1], rets[1:])[0, 1] if len(rets) > 1 else 0)
        if not autocorrs:
            return
        avg_ac = np.nanmean(autocorrs)
        self._regime = (
            "trending" if avg_ac > 0.05 else "mean_reverting" if avg_ac < -0.05 else "neutral"
        )

    # ========== Factor Computation ==========

    def _compute_all_factors(self, timestamp, universe):
        weights = dict(self.base_weights)
        if self._regime == "trending":
            weights["momentum"] += 0.10
            weights["reversal"] -= 0.05
        elif self._regime == "mean_reverting":
            weights["momentum"] -= 0.05
            weights["reversal"] += 0.10
        # Normalize
        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}

        momentum = self._compute_factor(timestamp, universe, "momentum", 20)
        reversal = self._compute_factor(timestamp, universe, "reversal", 5)
        lowvol = self._compute_factor(timestamp, universe, "lowvol", 20)
        turnover = self._compute_factor(timestamp, universe, "turnover", 5)
        quality = self._compute_factor(timestamp, universe, "quality", 20)
        size = self._compute_factor(timestamp, universe, "size", 1)

        alpha = {}
        for sym in universe:
            vals = {
                "momentum": momentum.get(sym, 0),
                "reversal": reversal.get(sym, 0),
                "lowvol": lowvol.get(sym, 0),
                "turnover": turnover.get(sym, 0),
                "quality": quality.get(sym, 0),
                "size": size.get(sym, 0),
            }
            score = sum(weights[k] * vals[k] for k in weights)
            if score != 0 or any(v != 0 for v in vals.values()):
                alpha[sym] = score
        return alpha

    def _compute_factor(self, timestamp, universe, factor, window):
        values = {}
        raw = {}
        for sym in universe:
            data = self._bar_cache.get(sym)
            dates = self._bar_dates.get(sym, [])
            if data is None or len(data) < max(window, 20) + 2:
                continue
            idx = self._date_index(dates, timestamp)
            if idx is None or idx < window + 1:
                continue
            closes = data[:idx, 0]
            highs = data[:idx, 1]
            lows = data[:idx, 2]
            amounts = data[:idx, 5]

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
            elif factor == "quality":
                # Gross profitability: (high-low)/close stability as quality proxy
                # Higher gross margin = higher quality
                if len(closes) >= window + 1:
                    daily_range = (highs[-window:] - lows[-window:]) / (closes[-window:] + 1e-8)
                    raw[sym] = -(np.std(daily_range))
            elif factor == "size":
                # Small-cap proxy: negative log of average amount
                if len(amounts) >= max(window, 10):
                    avg_amount = np.mean(amounts[-10:]) + 1e-8
                    raw[sym] = -(np.log(avg_amount))

        if not raw:
            return {}
        raw_vals = np.array(list(raw.values()), dtype=np.float64)
        mean_r = np.mean(raw_vals)
        std_r = np.std(raw_vals) + 1e-8
        z_vals = np.clip((raw_vals - mean_r) / std_r, -3.0, 3.0)
        for i, sym in enumerate(raw):
            values[sym] = z_vals[i]
        return values

    # ========== Sector-Aware Ranking ==========

    def _sector_aware_ranking(self, alpha, timestamp):
        """Rank stocks within their top sectors, ensuring sector diversity."""
        symbols = list(alpha.keys())
        sectors = defaultdict(list)
        for sym in symbols:
            sec = self._get_sector(sym)
            sectors[sec].append(sym)

        # Rank sectors by total alpha
        sector_score = {}
        for sec, syms in sectors.items():
            scores = sorted([alpha[s] for s in syms], reverse=True)
            sector_score[sec] = np.mean(scores[:5]) if scores else 0

        top_sectors = sorted(sector_score, key=sector_score.get, reverse=True)[:8]

        # Within each top sector, pick the best stocks
        ranked = []
        for sec in top_sectors:
            sec_stocks = sorted(sectors[sec], key=lambda s: alpha[s], reverse=True)
            # Take top 3 from each sector (ensures diversity)
            ranked.extend(sec_stocks[:3])

        # Fill remaining slots with best remaining stocks
        remaining = [s for s in symbols if s not in ranked]
        remaining.sort(key=lambda s: alpha[s], reverse=True)
        ranked.extend(remaining)

        # Deduplicate while preserving order
        seen = set()
        result = []
        for s in ranked:
            if s not in seen:
                seen.add(s)
                result.append(s)
        return result

    def _get_sector(self, symbol):
        if len(symbol) >= 3 and symbol[0].isdigit():
            if symbol.startswith("60"):
                return "SH_main"
            if symbol.startswith("00"):
                return "SZ_main"
            if symbol.startswith("30"):
                return "chinext"
            if symbol.startswith("68"):
                return "star"
        return "other"

    # ========== Risk-Parity Sizing ==========

    def _risk_parity_weights(self, selected, timestamp):
        """Position size inversely proportional to 20d volatility."""
        vols = {}
        for sym in selected:
            data = self._bar_cache.get(sym)
            dates = self._bar_dates.get(sym, [])
            if data is None:
                vols[sym] = 0.03
                continue
            idx = self._date_index(dates, timestamp)
            if idx is None or idx < 22:
                vols[sym] = 0.03
                continue
            closes = data[:idx, 0]
            if len(closes) < 22:
                vols[sym] = 0.03
                continue
            rets = np.diff(closes[-22:]) / (closes[-22:-1] + 1e-8)
            vols[sym] = np.std(rets) * np.sqrt(252) if len(rets) > 1 else 0.03

        # Risk parity: weight = 1/vol
        inv_vols = {s: 1.0 / max(vols.get(s, 0.03), 0.01) for s in selected}
        total = sum(inv_vols.values())
        if total <= 0:
            w = (1.0 - self.cash_buffer) / len(selected)
            return {s: w for s in selected}

        raw = {s: inv_vols[s] / total * (1.0 - self.cash_buffer) for s in selected}
        # Clamp
        weights = {s: max(0.015, min(self.max_position_pct, raw[s])) for s in selected}
        # Renormalize
        w_total = sum(weights.values())
        if w_total > 0:
            scale = (1.0 - self.cash_buffer) / w_total
            weights = {s: w * scale for s, w in weights.items()}

        return self._apply_sector_cap(selected, weights)

    def _apply_sector_cap(self, selected, weights):
        sec_exp = defaultdict(float)
        sec_stocks = defaultdict(list)
        for sym in selected:
            sec = self._get_sector(sym)
            sec_exp[sec] += weights.get(sym, 0)
            sec_stocks[sec].append(sym)
        for sec, exp in sec_exp.items():
            if exp > self.sector_cap:
                for sym in sec_stocks[sec]:
                    weights[sym] *= self.sector_cap / exp
        return weights

    # ========== Market Timing (Volume-Confirmed) ==========

    def _market_healthy(self, timestamp):
        if not self._cache_loaded:
            return True
        proxy = list(self._bar_cache.keys())[:60]
        if len(proxy) < 10:
            return True
        above_ma = 0
        vol_up = 0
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
            volumes = data[:idx, 4]
            if len(closes) < 22 or len(volumes) < 11:
                continue
            ma20 = np.mean(closes[-20:])
            current = closes[-1]
            if current > ma20:
                above_ma += 1
            if np.mean(volumes[-5:]) > np.mean(volumes[-10:-5]):
                vol_up += 1
            total += 1
        if total < 5:
            return True
        breadth = above_ma / total
        vol_ratio = vol_up / total if total > 0 else 0.5
        # Stricter: require both price breadth > 45% AND volume expansion
        healthy = breadth >= 0.45 and vol_ratio >= 0.40
        if not healthy:
            logger.info(f"Market BEAR: breadth={breadth:.0%} vol_up={vol_ratio:.0%}")
        return healthy

    # ========== Stop Loss & Rebalance ==========

    def _go_to_cash(self, timestamp):
        for sym, pos in self.get_positions().items():
            if pos.settled_quantity > 0 and sym not in self._sold_this_bar:
                self.sell(sym, pos.settled_quantity)
                self._sold_this_bar.add(sym)

    def _check_stop_loss(self, timestamp):
        prices = self.get_current_prices()
        for sym, pos in self.get_positions().items():
            if pos.settled_quantity <= 0:
                continue
            price = prices.get(sym)
            if price is None:
                continue
            entry = self._entry_prices.get(sym, pos.avg_cost)
            if entry > 0 and (price / entry - 1) < -self.stop_loss_pct:
                if sym not in self._sold_this_bar:
                    self.sell(sym, pos.settled_quantity)
                    self._sold_this_bar.add(sym)
                self._entry_prices.pop(sym, None)

    def _date_index(self, dates, target):
        for i in range(len(dates) - 1, -1, -1):
            if dates[i] <= target:
                return i + 1
        return None

    def _advance_days(self, d, n):
        return d + timedelta(days=n)

    def _rebalance(self, timestamp, target_weights):
        current = self.get_positions()
        prices = self.get_current_prices()
        pv = self.get_portfolio_value()
        for sym, pos in current.items():
            if pos.settled_quantity <= 0:
                continue
            if sym not in target_weights and sym not in self._sold_this_bar:
                self.sell(sym, pos.settled_quantity)
                self._trades_today += 1
                self._sold_this_bar.add(sym)
        for sym, tw in target_weights.items():
            tv = pv * tw
            price = prices.get(sym)
            if price is None or price <= 0:
                continue
            cp = current.get(sym)
            cv = cp.settled_quantity * price if cp else 0.0
            diff = tv - cv
            if abs(diff) < price * 100:
                continue
            if diff > 0:
                qty = int(diff / price / 100) * 100
                if qty > 0:
                    self.buy(sym, qty)
                    self._trades_today += 1
            elif diff < 0:
                qty = int(-diff / price / 100) * 100
                cq = cp.settled_quantity if cp else 0
                qty = min(qty, cq)
                if qty > 0:
                    self.sell(sym, qty)
                    self._trades_today += 1
