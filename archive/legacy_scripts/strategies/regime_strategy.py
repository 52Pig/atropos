"""Regime Strategy — market-state-driven multi-strategy switching.

Detects market regime from breadth (% stocks above 20-day MA):
  - Bull (>60%): Dragon aggressive (10 stocks, 5% pos, 4% SL, 3-day rebalance)
  - Neutral (40-60%): Dragon standard (10 stocks, 3% pos, 3% SL, 5-day rebalance)
  - Bear (<40%): MultiFactor defensive (8 stocks, 2% pos, 2% SL, cash reserve)

Single unified portfolio, strategy switches per rebalance cycle.
"""

import logging
from datetime import date as DateType
import numpy as np
from .base import Strategy

logger = logging.getLogger(__name__)

# Regime parameters
REGIME_CFG = {
    "bull": {
        "top_n": 10,
        "max_pos": 0.05,
        "sl": 0.04,
        "rebal": 3,
        "score_source": "dragon",
        "cash_buffer": 0.05,
        "name": "Bull-Dragon",
    },
    "neutral": {
        "top_n": 10,
        "max_pos": 0.03,
        "sl": 0.03,
        "rebal": 5,
        "score_source": "dragon",
        "cash_buffer": 0.10,
        "name": "Neutral-Dragon",
    },
    "bear": {
        "top_n": 8,
        "max_pos": 0.02,
        "sl": 0.02,
        "rebal": 7,
        "score_source": "multifactor",
        "cash_buffer": 0.30,
        "name": "Bear-MF",
    },
}


class RegimeStrategy(Strategy):
    """Market regime adaptive strategy.

    Args:
        dragon_scores: {date: {code: score}} — Dragon model predictions
        mf_scores: {date: {code: score}} — MultiFactor scores
        bar_reader: StockBarReader for breadth calculation
    """

    def __init__(self, dragon_scores: dict, mf_scores: dict, bar_reader=None, name: str = "Regime"):
        super().__init__(name=name)
        self._dragon = dragon_scores
        self._mf = mf_scores
        self._bar_reader = bar_reader
        self._dragon_snaps = sorted(dragon_scores.keys())
        self._mf_snaps = sorted(mf_scores.keys())

        # State
        self._current_regime = "neutral"
        self._last_rebalance = None
        self._position_highs = {}
        self._peak_nav = 0.0
        self._prev_nav = 0.0
        self._daily_rets = []
        self._sold_this_bar: set[str] = set()

        # Score floor caches per source: {as_of_snapshot_date: floor}, computed
        # lazily using only snapshots known as of that date (no look-ahead bias).
        self._dragon_floor_cache = {}
        self._mf_floor_cache = {}

    def on_init(self):
        logger.info(
            f"RegimeStrategy: dragon={len(self._dragon_snaps)}snaps mf={len(self._mf_snaps)}snaps"
        )

    def on_start(self):
        self._last_rebalance = None
        self._peak_nav = self._portfolio.cash if self._portfolio else 0

    # ---- Market Breadth ----

    def _compute_breadth(self, ts: DateType) -> float:
        """% of sampled stocks above 20-day MA. Uses bar_reader for price data."""
        if self._bar_reader is None:
            return 0.50  # Default to neutral if no data

        codes = self._bar_reader.codes()
        if len(codes) < 100:
            return 0.50

        # Sample ~300 stocks for speed
        sample = codes[:: max(1, len(codes) // 300)][:300]
        above = 0
        total = 0

        for code in sample:
            arr = self._bar_reader.get_arrays(code, ts)
            if arr is None or len(arr["closes"]) < 30:
                continue
            closes = arr["closes"]
            if len(closes) < 20:
                continue
            ma20 = np.mean(closes[-20:])
            if closes[-1] > ma20:
                above += 1
            total += 1

        return above / max(total, 1)

    def _detect_regime(self, ts: DateType) -> str:
        breadth = self._compute_breadth(ts)
        if breadth > 0.60:
            return "bull"
        elif breadth < 0.40:
            return "bear"
        return "neutral"

    # ---- Score Access ----

    def _get_scores(self, ts: DateType, source: str) -> dict:
        scores_dict = self._dragon if source == "dragon" else self._mf
        snaps = self._dragon_snaps if source == "dragon" else self._mf_snaps
        best = None
        for sd in snaps:
            if sd <= ts:
                best = sd
        return scores_dict.get(best, {}) if best else {}

    def _get_score_floor(self, ts: DateType, source: str) -> float:
        """50th-percentile score floor using only snapshots known as of `ts`
        (avoids look-ahead bias from including future snapshots)."""
        scores_dict = self._dragon if source == "dragon" else self._mf
        snaps = self._dragon_snaps if source == "dragon" else self._mf_snaps
        cache = self._dragon_floor_cache if source == "dragon" else self._mf_floor_cache

        as_of = None
        for sd in snaps:
            if sd <= ts:
                as_of = sd

        cached = cache.get(as_of)
        if cached is not None:
            return cached

        all_scores = []
        for sd in snaps:
            if as_of is not None and sd > as_of:
                break
            all_scores.extend(scores_dict.get(sd, {}).values())
        floor = float(np.percentile(all_scores, 50)) if all_scores else 0.0
        cache[as_of] = floor
        return floor

    # ---- Main Loop ----

    def on_bar(self, ts: DateType):
        self._sold_this_bar = set()
        pv = self.get_portfolio_value()
        if pv > self._peak_nav:
            self._peak_nav = pv

        # Detect regime
        regime = self._detect_regime(ts)
        cfg = REGIME_CFG[regime]

        # Rebalance check
        if self._last_rebalance and (ts - self._last_rebalance).days < cfg["rebal"]:
            return

        # Get scores
        scores = self._get_scores(ts, cfg["score_source"])
        floor = self._get_score_floor(ts, cfg["score_source"])
        if not scores:
            return

        ranked = sorted(
            [(c, s) for c, s in scores.items() if s >= floor], key=lambda x: x[1], reverse=True
        )
        selected = [c for c, _ in ranked[: cfg["top_n"]]]
        if len(selected) < 3:
            return

        # Get prices
        all_needed = set(selected)
        for sym in self.get_positions():
            all_needed.add(sym)
        prices = (
            self._data_source.get_close_prices_batch(list(all_needed), ts)
            if self._data_source
            else {}
        )

        # ---- Stop Loss ----
        sl_count = 0
        positions = self.get_positions()
        for sym, pos in positions.items():
            if pos.settled_quantity <= 0:
                continue
            px = prices.get(sym, 0)
            if px <= 0:
                continue
            high = self._position_highs.get(sym, px)
            if px > high:
                self._position_highs[sym] = px
                continue
            if high > 0 and (px / high - 1) < -cfg["sl"] and sym not in self._sold_this_bar:
                self.sell(sym, pos.settled_quantity)
                self._sold_this_bar.add(sym)
                self._position_highs.pop(sym, None)
                sl_count += 1

        # ---- Sell non-selected ----
        for sym, pos in list(positions.items()):
            if sym not in selected and pos.settled_quantity > 0 and sym not in self._sold_this_bar:
                self.sell(sym, pos.settled_quantity)
                self._sold_this_bar.add(sym)
                self._position_highs.pop(sym, None)

        # ---- Buy selected ----
        cash = self.get_cash()
        reserve = pv * cfg["cash_buffer"]
        available = max(0, cash - reserve)
        weight = min(cfg["max_pos"], 0.85 / max(len(selected), 1))
        lot = 100
        bought = 0

        for code in selected:
            if code in positions:
                continue
            px = prices.get(code, 0)
            if px <= 0:
                continue
            qty = int(weight * pv / px / lot) * lot
            if qty < lot:
                continue
            cost = qty * px * 1.005
            if cost > available:
                continue
            self.buy(code, qty)
            available -= cost
            self._position_highs[code] = px
            bought += 1

        self._last_rebalance = ts

        logger.info(
            f"Regime [{cfg['name']}]: breadth={self._compute_breadth(ts):.1%}, "
            f"selected={len(selected)}, bought={bought}, sl={sl_count}, "
            f"top={selected[0]}:{scores.get(selected[0], 0):.3f}"
        )

    def on_end(self):
        pos = len(self.get_positions())
        logger.info(f"RegimeStrategy finished: {pos} positions, peak={self._peak_nav:,.0f}")
