"""Ensemble Strategy — combines MultiFactor alpha with SentimentMomentum regime detection.

Approach: run both sub-strategies and take the INTERSECTION of their top picks.
  - MultiFactor provides stable diversified alpha (momentum+reversal+lowvol+turnover)
  - SentimentMomentum provides aggressive regime detection (MA20 breadth + vol)

Allocation logic:
  BULL   (breadth>=70% & vol expanding): 90% exposure, top 8 intersection stocks
  NEUTRAL (breadth 40-70%): 50% exposure, top 15 intersection stocks
  BEAR   (breadth<40%): cash

The intersection approach means we only buy stocks that BOTH strategies agree on,
which should filter out noise and improve hit rate.
"""

import logging
from datetime import date as DateType, timedelta
from typing import Optional
import numpy as np

from .base import Strategy

logger = logging.getLogger(__name__)


class EnsembleStrategy(Strategy):
    """Dual-strategy ensemble with regime-based allocation."""

    def __init__(
        self,
        bull_top_n: int = 8,
        neutral_top_n: int = 15,
        bull_exposure: float = 0.90,
        neutral_exposure: float = 0.55,
        stop_loss: float = 0.05,
        take_profit: float = 0.12,
        dd_stop: float = 0.12,
        dd_freeze: int = 5,
        rebalance_days: int = 5,
        name: str = "Ensemble",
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

        # Factor weights for both sub-strategies
        self.factor_weights = {"momentum": 0.35, "reversal": 0.20, "lowvol": 0.30, "turnover": 0.15}
        # More aggressive weights for SentimentMom component
        self.agg_weights = {"momentum": 0.40, "reversal": 0.15, "lowvol": 0.25, "turnover": 0.20}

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
        logger.info(f"Ensemble preloaded {len(self._bar_cache)} stocks")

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
                    logger.warning(f"Ensemble DD STOP: {dd:.2%}, frozen until {self._frozen_until}")
                return
        if self._frozen_until and timestamp < self._frozen_until:
            for sym, pos in self.get_positions().items():
                if pos.settled_quantity > 0 and sym not in self._sold_this_bar:
                    self.sell(sym, pos.settled_quantity)
                    self._sold_this_bar.add(sym)
            return
        self._frozen_until = None

        # Check stops
        self._check_stops(timestamp)

        # Rebalance schedule
        self._days_since += 1
        if self._days_since < self.rebalance_days:
            return
        self._days_since = 0

        # Regime detection (same as SentimentMomentum)
        regime = self._detect_regime(timestamp)

        if regime == "BEAR":
            self._liquidate()
            self._last_rebalance = timestamp
            return

        if not self._loaded:
            return

        # Compute BOTH factor models
        mf_scores = self._compute_factors(timestamp, self.factor_weights)  # MultiFactor
        sm_scores = self._compute_factors(timestamp, self.agg_weights)  # SentimentMom

        if not mf_scores or not sm_scores:
            return

        top_n = self.bull_top_n if regime == "BULL" else self.neutral_top_n
        exposure = self.bull_exposure if regime == "BULL" else self.neutral_exposure
        weight = exposure / top_n

        # Get top 3x candidates from each model
        mf_ranked = sorted(mf_scores, key=mf_scores.get, reverse=True)[: top_n * 3]
        sm_ranked = sorted(sm_scores, key=sm_scores.get, reverse=True)[: top_n * 3]

        # --- ENSEMBLE LOGIC ---
        if regime == "BULL":
            # Bull: take INTERSECTION of top 3x lists, then rank by avg score → top_n
            common = set(mf_ranked) & set(sm_ranked)
            if len(common) >= top_n:
                # Both models agree — use intersection
                avg_scores = {s: (mf_scores.get(s, 0) + sm_scores.get(s, 0)) / 2 for s in common}
                selected = sorted(avg_scores, key=avg_scores.get, reverse=True)[:top_n]
            else:
                # Not enough overlap — use MultiFactor's picks (more stable)
                selected = mf_ranked[:top_n]
        else:
            # Neutral: take MultiFactor's top picks (more diversified, lower risk)
            selected = mf_ranked[:top_n]

        # Execute
        self._rebalance(timestamp, selected, weight)
        self._last_rebalance = timestamp
        logger.info(f"Ensemble {timestamp}: regime={regime} top_n={top_n} selected={len(selected)}")

    # ========== Regime Detection ==========

    def _detect_regime(self, timestamp: DateType) -> str:
        if not self._loaded:
            return "NEUTRAL"
        proxy = list(self._bar_cache.keys())[:100]
        above, total, vol_up, vol_total = 0, 0, 0, 0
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

    def _compute_factors(self, timestamp: DateType, weights: dict) -> dict[str, float]:
        data = {}
        for sym, arr in self._bar_cache.items():
            dates = self._bar_dates[sym]
            idx = self._date_idx(dates, timestamp)
            if idx is None or idx < 25:
                continue
            closes = arr[max(0, idx - 25) : idx, 0]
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
                continue
            data[sym] = {"momentum": mom, "reversal": rev, "lowvol": lowvol, "turnover": turnover}
        if not data:
            return {}
        syms = list(data.keys())
        norm = {s: {} for s in syms}
        for fname in weights:
            vals = np.array([data[s][fname] for s in syms])
            mean, std = np.mean(vals), np.std(vals)
            if std < 1e-10:
                std = 1.0
            z = np.clip((vals - mean) / std, -3.0, 3.0)
            for i, s in enumerate(syms):
                norm[s][fname] = float(z[i])
        return {s: sum(norm[s][f] * w for f, w in weights.items()) for s in syms}

    # ========== Stops & Liquidation ==========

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
                if sym in self._sold_this_bar:
                    continue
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
            f"Ensemble finished. Positions: {len(self.get_positions())}, Trades: {self._trades}"
        )
