"""Sentiment-Momentum Alpha Strategy — targeting >90% return, <20% drawdown.

Core innovations over MultiFactor:
  1. Adaptive position sizing based on market regime (bull/neutral/bear)
  2. Concentrated portfolio in bull markets (top 8 stocks)
  3. Market regime detection using MA20 breadth + volume confirmation
  4. Aggressive take-profit at +12% to lock in gains
  5. Rapid re-entry after drawdown freeze (3-day cooldown vs 10)

Factor Model (same proven weights):
  - Momentum(20d): 35%, Reversal(5d): 20%
  - Low Volatility(20d): 30%, Turnover(5d): 15%

Regime-based allocation:
  BULL  (>70% stocks above MA20 + vol expanding): 90% invested, top 8 stocks
  NEUTRAL (40-70%): 50% invested, top 15 stocks
  BEAR   (<40%): 10% cash, wait
"""

import logging
from datetime import date as DateType, timedelta
from typing import Optional
import numpy as np

from .base import Strategy

logger = logging.getLogger(__name__)


class SentimentMomentumStrategy(Strategy):
    """High-alpha strategy with adaptive market regime detection."""

    def __init__(
        self,
        bull_top_n: int = 8,
        neutral_top_n: int = 15,
        bull_exposure: float = 0.90,
        neutral_exposure: float = 0.50,
        stop_loss: float = 0.05,
        take_profit: float = 0.12,
        dd_stop: float = 0.10,  # tighter: 10% (was 15%)
        dd_freeze: int = 3,  # faster recovery: 3 days (was 10)
        rebalance_days: int = 5,
        name: str = "SentimentMom",
    ):
        super().__init__(name=name)
        self.bull_top_n = bull_top_n
        self.neutral_top_n = neutral_top_n
        self.bull_exposure = bull_exposure
        self.neutral_exposure = neutral_exposure
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.dd_stop = dd_stop
        self.dd_freeze = dd_freeze
        self.rebalance_days = rebalance_days

        self.factor_weights = {"momentum": 0.35, "reversal": 0.20, "lowvol": 0.30, "turnover": 0.15}

        self._last_rebalance: Optional[DateType] = None
        self._days_since: int = 999
        self._peak_nav: float = 0.0
        self._frozen_until: Optional[DateType] = None
        self._entry_prices: dict[str, float] = {}
        self._bar_cache: dict[str, np.ndarray] = {}
        self._bar_dates: dict[str, list[DateType]] = {}
        self._loaded: bool = False
        self._trades: int = 0
        self._sold_this_bar: set[str] = set()

    def on_start(self):
        self._preload()

    def _preload(self):
        if self._data_source is None:
            return
        universe = self._data_source.available_symbols()
        start = self._config.start_date - timedelta(days=120)
        end = self._config.end_date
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
        self._loaded = True
        logger.info(f"SentimentMom preloaded {len(self._bar_cache)} stocks")

    def on_bar(self, timestamp: DateType):
        self._sold_this_bar = set()
        pv = self.get_portfolio_value()
        if pv > self._peak_nav:
            self._peak_nav = pv

        # Drawdown stop
        if self._peak_nav > 0 and self.dd_stop > 0:
            dd = (self._peak_nav - pv) / self._peak_nav
            if dd >= self.dd_stop:
                if self._frozen_until is None:
                    self._frozen_until = timestamp + timedelta(days=self.dd_freeze)
                    self._liquidate()
                    logger.warning(
                        f"SentimentMom DD STOP: {dd:.2%}, frozen until {self._frozen_until}"
                    )
                return
        if self._frozen_until and timestamp < self._frozen_until:
            for sym, pos in self.get_positions().items():
                if pos.settled_quantity > 0 and sym not in self._sold_this_bar:
                    self.sell(sym, pos.settled_quantity)
                    self._sold_this_bar.add(sym)
            return
        self._frozen_until = None

        # Check stops on existing positions
        self._check_stops(timestamp)

        # Rebalance schedule
        self._days_since += 1
        if self._days_since < self.rebalance_days:
            return
        self._days_since = 0

        # Market regime detection
        regime = self._detect_regime(timestamp)
        logger.info(f"SentimentMom {timestamp}: regime={regime}")

        if regime == "BEAR":
            self._liquidate()
            self._last_rebalance = timestamp
            return

        # Select stocks
        if not self._loaded:
            return
        top_n = self.bull_top_n if regime == "BULL" else self.neutral_top_n
        exposure = self.bull_exposure if regime == "BULL" else self.neutral_exposure

        composite = self._compute_factors(timestamp)
        if not composite or len(composite) < top_n:
            return

        ranked = sorted(composite, key=composite.get, reverse=True)
        selected = ranked[:top_n]
        weight = exposure / top_n

        # Execute
        self._rebalance(timestamp, selected, weight)
        self._last_rebalance = timestamp

    # ========== Market Regime ==========

    def _detect_regime(self, timestamp: DateType) -> str:
        """BULL/NEUTRAL/BEAR based on MA20 breadth + volume trend."""
        if not self._loaded:
            return "NEUTRAL"
        proxy = list(self._bar_cache.keys())[:100]
        above, total = 0, 0
        vol_up, vol_total = 0, 0
        for sym in proxy:
            data = self._bar_cache.get(sym)
            dates = self._bar_dates.get(sym, [])
            if data is None or len(data) < 25:
                continue
            idx = self._date_idx(dates, timestamp)
            if idx is None or idx < 25:
                continue
            closes = data[:idx, 0]
            vols = data[:idx, 1]
            if len(closes) < 22:
                continue
            ma20 = np.mean(closes[-20:])
            if closes[-1] > ma20:
                above += 1
            total += 1
            if len(vols) >= 6:
                if np.mean(vols[-3:]) > np.mean(vols[-6:-3]):
                    vol_up += 1
                vol_total += 1
        if total < 10:
            return "NEUTRAL"
        breadth = above / total
        vol_ratio = vol_up / vol_total if vol_total > 5 else 0.5
        if breadth >= 0.70 and vol_ratio >= 0.50:
            return "BULL"
        if breadth < 0.40:
            return "BEAR"
        return "NEUTRAL"

    # ========== Factor Computation ==========

    def _compute_factors(self, timestamp: DateType) -> dict[str, float]:
        data = {}
        for sym, arr in self._bar_cache.items():
            dates = self._bar_dates[sym]
            idx = self._date_idx(dates, timestamp)
            if idx is None or idx < 25:
                continue
            closes = arr[max(0, idx - 25) : idx, 0]  # up to yesterday
            vols = arr[max(0, idx - 25) : idx, 1]
            if len(closes) < 23:
                continue

            mom = float(closes[-1] / closes[-21] - 1) if closes[-21] > 0 else 0
            rev = -float(closes[-1] / closes[-6] - 1) if len(closes) >= 6 and closes[-6] > 0 else 0
            rets = np.diff(closes[-21:]) / (closes[-21:-1] + 1e-10)
            lowvol = -float(np.std(rets))
            turnover = -float(np.mean(vols[-5:]))
            avg_amt = float(np.mean(vols[-5:])) * closes[-1]
            if avg_amt < 10_000_000:
                continue  # liquidity
            data[sym] = {"momentum": mom, "reversal": rev, "lowvol": lowvol, "turnover": turnover}

        if not data:
            return {}
        syms = list(data.keys())
        norm = {s: {} for s in syms}
        for fname in self.factor_weights:
            vals = np.array([data[s][fname] for s in syms])
            mean, std = np.mean(vals), np.std(vals)
            if std < 1e-10:
                std = 1.0
            z = np.clip((vals - mean) / std, -3.0, 3.0)
            for i, s in enumerate(syms):
                norm[s][fname] = float(z[i])
        return {s: sum(norm[s][f] * w for f, w in self.factor_weights.items()) for s in syms}

    # ========== Stop Checks ==========

    def _check_stops(self, timestamp: DateType):
        prices = self.get_current_prices()
        for sym, pos in list(self.get_positions().items()):
            if pos.settled_quantity <= 0:
                continue
            px = prices.get(sym, 0)
            if px <= 0:
                continue
            ep = self._entry_prices.get(sym, pos.avg_cost)
            ret = (px / ep - 1) if ep > 0 else 0
            if ret < -self.stop_loss or ret > self.take_profit:
                self.sell(sym, pos.settled_quantity)
                self._sold_this_bar.add(sym)
                self._entry_prices.pop(sym, None)
                self._trades += 1

    def _liquidate(self):
        for sym, pos in self.get_positions().items():
            if pos.settled_quantity > 0 and sym not in self._sold_this_bar:
                self.sell(sym, pos.settled_quantity)
                self._sold_this_bar.add(sym)
                self._trades += 1
        self._entry_prices.clear()

    # ========== Rebalance ==========

    def _rebalance(self, timestamp, selected, weight):
        positions = self.get_positions()
        prices = self.get_current_prices()
        pv = self.get_portfolio_value()
        cash = self.get_cash()
        lot = 100

        for sym, pos in list(positions.items()):
            if sym not in selected and pos.settled_quantity > 0 and sym not in self._sold_this_bar:
                self.sell(sym, pos.settled_quantity)
                self._sold_this_bar.add(sym)
                self._entry_prices.pop(sym, None)
                self._trades += 1

        available = max(0, cash - pv * 0.05)
        for sym in selected:
            px = prices.get(sym, 0)
            if px <= 0:
                continue
            pos = positions.get(sym)
            cur_qty = pos.quantity if pos else 0
            target_val = weight * pv
            cur_val = cur_qty * px
            delta = target_val - cur_val
            if abs(delta) < px * lot:
                continue
            dq = int(delta / px)
            dq = (dq // lot) * lot
            if dq > 0 and dq * px * 1.005 <= available:
                self.buy(sym, dq)
                self._entry_prices[sym] = px
                available -= dq * px * 1.005
                self._trades += 1
            elif dq < 0 and sym not in self._sold_this_bar:
                sq = min(-dq, pos.settled_quantity if pos else 0)
                sq = (sq // lot) * lot
                if sq > 0:
                    self.sell(sym, sq)
                    self._sold_this_bar.add(sym)
                    self._trades += 1

    def _date_idx(self, dates, target):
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
        logger.info(
            f"SentimentMom finished. Positions: {len(self.get_positions())}, Trades: {self._trades}"
        )
