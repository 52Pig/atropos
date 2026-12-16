"""Dragon Strategy — model-driven leader selection with Atropos engine integration.

Monthly snapshot scoring (no look-ahead bias), daily top-N selection,
5-day full rebalance, T+1 settlement via SimulatedBroker.

V7 Improvements over V6:
  - Market breadth filter: skip buying when >15% of universe is limit-down
  - Gradual DD response: reduce to 50% positions instead of 100% liquidation
  - Score-weighted position sizing: higher-score stocks get larger allocation
  - Crash detection: if 2+ positions hit stop-loss on same day, halve exposure

Memory: Uses DataSource.get_close_prices_batch() for on-demand price lookups.
"""

import logging
from datetime import date as DateType, timedelta
from typing import Optional

import numpy as np

from .base import Strategy

logger = logging.getLogger(__name__)


class DragonStrategy(Strategy):
    """Dragon leader strategy using pre-computed monthly model scores.

    Args:
        monthly_scores: {snap_date: {code: score}} — pre-computed model predictions
        top_n: number of stocks to hold
        rebalance_days: days between full rebalances
        max_position_pct: max weight per position
        stop_loss_pct: per-position stop loss threshold
        portfolio_dd_stop: portfolio-level drawdown stop (0 = disabled)
        portfolio_dd_freeze: days to freeze trading after DD stop
        market_breadth_threshold: if > this fraction of universe is limit-down,
            skip buying (default 0.20)
    """

    def __init__(
        self,
        monthly_scores: dict,
        top_n: int = 15,
        rebalance_days: int = 5,
        max_position_pct: float = 0.08,
        stop_loss_pct: float = 0.05,
        portfolio_dd_stop: float = 0.15,
        portfolio_dd_freeze: int = 10,
        market_breadth_threshold: float = 0.15,
        crash_sl_threshold: int = 5,
        sl_grace_days: int = 2,
        score_floor_pct: float = 0.50,
        name: str = "Dragon",
    ):
        super().__init__(name=name)
        self._monthly_scores = monthly_scores
        self.top_n = top_n
        self.rebalance_days = rebalance_days
        self.max_position_pct = max_position_pct
        self.stop_loss_pct = stop_loss_pct
        self.portfolio_dd_stop = portfolio_dd_stop
        self.portfolio_dd_freeze = portfolio_dd_freeze
        self.market_breadth_threshold = market_breadth_threshold
        self.crash_sl_threshold = crash_sl_threshold
        self.sl_grace_days = sl_grace_days
        self.score_floor_pct = score_floor_pct

        # Mutable state
        self._last_rebalance: Optional[DateType] = None
        self._days_since_rebalance: int = 999
        self._peak_nav: float = 0.0
        self._trailing_peak: float = 0.0
        self._dd_frozen_until: Optional[DateType] = None
        self._dd_level: int = 0  # 0=normal, 1=halved, 2=cash
        self._entry_prices: dict[str, float] = {}
        self._entry_dates: dict[str, DateType] = {}
        self._position_highs: dict[str, float] = {}  # Trailing stop high-water mark
        self._trades_today: int = 0
        self._sl_count_today: int = 0
        self._sold_this_bar: set[str] = (
            set()
        )  # Guard against re-selling same symbol twice in one bar
        self._sl_history: list[int] = []  # Last 5 days' SL counts for trend detection
        self._recovery_step: int = 0
        self._post_break_until: Optional[DateType] = None

        # Volatility targeting
        self._daily_rets: list[float] = []  # Recent daily returns for vol calc
        self._vol_window: int = 10
        self._target_annual_vol: float = 0.20  # Target 20% annualized vol (tighter)

        # Daily risk tracking
        self._prev_pv: float = 0.0
        self._consecutive_loss_days: int = 0
        self.daily_loss_circuit: float = 0.07  # 7% single-day loss → circuit breaker

        # Pre-sort snapshot dates for O(log N) lookup
        self._snap_dates = sorted(monthly_scores.keys())

        # Score floor cache: {as_of_snapshot_date: floor_value}, computed lazily
        # per-rebalance using only snapshots known as of that date (no look-ahead).
        self._score_floor_cache: dict = {}

    # ---- Lifecycle ----

    def on_init(self):
        logger.info(
            f"DragonStrategy v8: top_n={self.top_n}, "
            f"rebalance={self.rebalance_days}d, sl={self.stop_loss_pct:.0%}, "
            f"dd_stop={self.portfolio_dd_stop:.0%}, dd_freeze={self.portfolio_dd_freeze}d, "
            f"crash_thresh={self.crash_sl_threshold}SLs, grace={self.sl_grace_days}d, "
            f"score_floor_pct={self.score_floor_pct:.0%}, "
            f"snapshots={len(self._snap_dates)}"
        )

    def on_start(self):
        self._last_rebalance = None
        self._days_since_rebalance = 999
        self._peak_nav = self._portfolio.cash if self._portfolio else 0.0
        self._trailing_peak = self._peak_nav
        self._dd_level = 0
        self._recovery_step = 0
        self._sl_count_today = 0
        self._entry_prices.clear()
        self._entry_dates.clear()
        self._position_highs.clear()

    def on_bar(self, timestamp: DateType):
        pv = self.get_portfolio_value()
        self._sl_count_today = 0
        self._sold_this_bar = set()

        # ---- Daily loss circuit breaker (before anything else) ----
        if self._prev_pv > 0:
            daily_ret = (pv - self._prev_pv) / self._prev_pv
            if daily_ret < -self.daily_loss_circuit:
                logger.warning(
                    f"Dragon: DAILY LOSS {daily_ret:.2%} at {timestamp} "
                    f"({self._prev_pv:,.0f}→{pv:,.0f}), circuit breaker!"
                )
                self._reduce_positions(timestamp, 0.50)
                self._dd_frozen_until = timestamp + timedelta(days=2)
                self._recovery_step = 1
                self._prev_pv = pv
                return

        # Track daily returns for volatility targeting
        if self._prev_pv > 0:
            daily_ret = (pv - self._prev_pv) / self._prev_pv
            self._daily_rets.append(daily_ret)
            if len(self._daily_rets) > self._vol_window:
                self._daily_rets.pop(0)

        self._prev_pv = pv

        # Compute vol scaling factor
        vol_scale = 1.0
        if len(self._daily_rets) >= 5:
            realized_vol = np.std(self._daily_rets) * np.sqrt(252)  # Annualized
            if realized_vol > 0.01:
                vol_scale = min(1.0, self._target_annual_vol / realized_vol)
            if vol_scale < 0.25:
                vol_scale = 0.25  # Floor at 25% — never go below 25% exposure

        # Track peak NAV and trailing peak
        if pv > self._peak_nav:
            self._peak_nav = pv
        if pv > self._trailing_peak:
            self._trailing_peak = pv

        # ---- Portfolio DD management (GRADUAL) ----
        if self._dd_frozen_until is not None:
            if timestamp < self._dd_frozen_until:
                for sym, pos in self.get_positions().items():
                    if pos.settled_quantity > 0 and sym not in self._sold_this_bar:
                        self.sell(sym, pos.settled_quantity)
                        self._sold_this_bar.add(sym)
                return
            # Unfreeze: start gradual recovery ramp
            self._dd_frozen_until = None
            if self._dd_level >= 1:
                self._recovery_step = self._dd_level  # Start recovery ramp
                self._dd_level = max(0, self._dd_level - 1)
            self._trailing_peak = pv
            logger.info(
                f"Dragon: DD level→{self._dd_level}, recovery_step={self._recovery_step}, "
                f"freeze lifted at {timestamp}"
            )

        # ---- Check DD stop (graduated response, trailing peak) ----
        if self._trailing_peak > 0 and self.portfolio_dd_stop > 0:
            current_dd = (self._trailing_peak - pv) / self._trailing_peak
            if current_dd >= self.portfolio_dd_stop:
                if self._dd_level == 0:
                    self._dd_level = 1
                    self._reduce_positions(timestamp, 0.50)
                    self._dd_frozen_until = timestamp + timedelta(days=self.portfolio_dd_freeze)
                    logger.warning(
                        f"Dragon: DD L1 {current_dd:.2%} (trail={self._trailing_peak:,.0f} "
                        f"curr={pv:,.0f}), halved, frozen until {self._dd_frozen_until}"
                    )
                elif self._dd_level == 1:
                    self._dd_level = 2
                    self._go_to_cash(timestamp)
                    self._dd_frozen_until = timestamp + timedelta(days=self.portfolio_dd_freeze * 2)
                    logger.warning(
                        f"Dragon: DD L2 {current_dd:.2%} (trail={self._trailing_peak:,.0f} "
                        f"curr={pv:,.0f}), cash, frozen until {self._dd_frozen_until}"
                    )
                return

        # ---- Per-position stop loss (with grace period for new entries) ----
        self._check_stop_loss(timestamp)

        # ---- SL acceleration: if SL count is trending up, pre-emptively halve ----
        self._sl_history.append(self._sl_count_today)
        if len(self._sl_history) > 5:
            self._sl_history.pop(0)
        if len(self._sl_history) >= 3 and self._dd_level == 0:
            recent = self._sl_history[-3:]
            if recent[2] >= 2 and recent[2] > recent[1] and recent[1] > 0:
                logger.warning(
                    f"Dragon: SL acceleration {self._sl_history[-3:]} at {timestamp}, halving"
                )
                self._reduce_positions(timestamp, 0.50)
                self._dd_frozen_until = timestamp + timedelta(days=3)
                self._recovery_step = 1
                return

        # ---- Crash detection: V8 — higher threshold, shorter freeze ----
        if self._sl_count_today >= self.crash_sl_threshold:
            logger.warning(f"Dragon: CRASH {self._sl_count_today} SLs at {timestamp}, halving")
            self._reduce_positions(timestamp, 0.50)
            self._dd_frozen_until = timestamp + timedelta(days=2)
            self._recovery_step = 1
            return

        # ---- Pre-holiday: tiered reduction based on break length ----
        break_gap = self._get_next_break_gap(timestamp)
        if break_gap >= 4 and self._dd_level == 0 and self.get_positions():
            if break_gap >= 5:
                keep_frac = 0.25  # Long holiday (Spring Festival, Labor Day)
            else:
                keep_frac = 0.50  # 4-day weekend
            logger.info(
                f"Dragon: Pre-break gap={break_gap}d, reduce to {keep_frac:.0%} at {timestamp}"
            )
            self._reduce_positions(timestamp, keep_frac)
            self._recovery_step = 2 if keep_frac == 0.25 else 1
            self._post_break_until = timestamp + timedelta(days=break_gap + 1)

        # ---- Rebalance schedule ----
        self._days_since_rebalance += 1
        if self._days_since_rebalance < self.rebalance_days:
            return
        self._days_since_rebalance = 0

        # ---- Post-break caution: skip new buys on first day back ----
        if self._post_break_until is not None:
            if timestamp <= self._post_break_until:
                # Only trim, don't add new positions
                self._check_stop_loss(timestamp)
                return
            self._post_break_until = None

        # ---- Market stress index (only when we have skin in the game) ----
        stress_level = self._check_market_stress(timestamp) if self.get_positions() else 0
        if stress_level >= 2:
            # Extreme stress: go to cash proactively
            logger.warning(
                f"Dragon: EXTREME market stress L{stress_level} at {timestamp}, going to cash"
            )
            self._go_to_cash(timestamp)
            self._dd_frozen_until = timestamp + timedelta(days=3)
            self._recovery_step = 2
            return
        elif stress_level == 1:
            # Elevated stress: halve exposure
            logger.warning(f"Dragon: Elevated market stress at {timestamp}, halving")
            self._reduce_positions(timestamp, 0.50)
            self._recovery_step = 1

        # ---- Market breadth filter ----
        if self._check_market_breadth(timestamp):
            logger.warning(f"Dragon: Market breadth warn at {timestamp}, skip rebalance")
            return

        # ---- Select stocks ----
        scores = self._get_current_scores(timestamp)
        if not scores:
            return

        symbols_needed = set(scores.keys())
        for sym in self.get_positions():
            symbols_needed.add(sym)

        prices = (
            self._data_source.get_close_prices_batch(list(symbols_needed), timestamp)
            if self._data_source
            else {}
        )

        score_floor = self._get_score_floor(timestamp)
        candidates = {}
        for code, score in scores.items():
            px = prices.get(code)
            if px and px > 0 and score >= score_floor:
                candidates[code] = score

        if len(candidates) < 5:
            logger.debug(f"Dragon: only {len(candidates)} cand at {timestamp}")
            return

        ranked = sorted(candidates, key=candidates.get, reverse=True)
        selected = ranked[: self.top_n]

        # ---- Full rebalance ----
        self._trades_today = 0

        # Sell NOT in selected (always sell, even during recovery)
        current = self.get_positions()
        selected_set = set(selected)
        for sym, pos in list(current.items()):
            if (
                pos.settled_quantity > 0
                and sym not in selected_set
                and sym not in self._sold_this_bar
            ):
                self.sell(sym, pos.settled_quantity)
                self._sold_this_bar.add(sym)
                self._trades_today += 1
                self._entry_prices.pop(sym, None)
                self._entry_dates.pop(sym, None)

        # ---- Exposure ramp: gradual recovery from DD/crash ----
        pv = self.get_portfolio_value()
        cash = self.get_cash()
        lot = 100

        if self._recovery_step > 0:
            # Ramp: step 2→75%, step 1→50%, step 0→100%
            exposure_mult = {2: 0.75, 1: 0.50, 0: 1.0}[self._recovery_step]
            self._recovery_step -= 1
            logger.info(f"Dragon: Recovery ramp exposure={exposure_mult:.0%} at {timestamp}")
        elif self._dd_level == 0:
            exposure_mult = 1.0
        else:
            exposure_mult = 0.50

        # Apply vol targeting: reduce exposure when recent volatility is high
        effective_mult = exposure_mult * vol_scale
        if vol_scale < 0.90:
            logger.info(
                f"Dragon: Vol scale {vol_scale:.0%} (realized vol high), "
                f"exposure {exposure_mult:.0%}→{effective_mult:.0%}"
            )
        target_exposure = pv * effective_mult

        if selected:
            sel_scores = np.array([candidates[s] for s in selected], dtype=np.float64)
            score_min = sel_scores.min()
            score_range = sel_scores.max() - score_min + 1e-10
            score_weights = 0.5 + (sel_scores - score_min) / score_range
            score_weights = score_weights / score_weights.sum()

            for i, code in enumerate(selected):
                px = prices.get(code, 0)
                if px <= 0:
                    continue
                target_value = target_exposure * score_weights[i]
                target_value = min(target_value, pv * self.max_position_pct)
                target_qty = int(target_value / px / lot) * lot
                if target_qty < lot:
                    continue
                cost_est = target_qty * px * 1.005
                if cost_est > cash:
                    continue
                self.buy(code, target_qty)
                self._trades_today += 1
                self._entry_prices[code] = px
                self._entry_dates[code] = timestamp
                self._position_highs[code] = px
                cash -= cost_est

        self._last_rebalance = timestamp

        if self._trades_today > 0 or len(selected) > 0:
            top_info = f"top={selected[0]}:{candidates[selected[0]]:.3f}" if selected else ""
            logger.info(
                f"Dragon rebalance {timestamp}: {len(selected)} stocks, "
                f"trades={self._trades_today} {top_info}"
            )

    def on_end(self):
        positions = len(self.get_positions())
        logger.info(
            f"DragonStrategy v7 finished. Final positions: {positions}, "
            f"peak NAV: {self._peak_nav:,.0f}, dd_level: {self._dd_level}"
        )

    # ---- Internal helpers ----

    def _get_current_scores(self, timestamp: DateType) -> dict:
        """Return the most recent monthly snapshot scores ≤ timestamp."""
        best_date = None
        for sd in self._snap_dates:
            if sd <= timestamp:
                best_date = sd
            else:
                break
        if best_date is None:
            best_date = self._snap_dates[0] if self._snap_dates else None
        if best_date is None:
            return {}
        return self._monthly_scores.get(best_date, {})

    def _get_score_floor(self, timestamp: DateType) -> float:
        """Score floor from the percentile of scores across snapshots known as of
        `timestamp` only. Computed lazily per as-of snapshot date and cached, so it
        never uses information from future snapshots (avoids look-ahead bias).
        """
        as_of = None
        for sd in self._snap_dates:
            if sd <= timestamp:
                as_of = sd
            else:
                break
        if as_of is None:
            as_of = self._snap_dates[0] if self._snap_dates else None
        if as_of is None:
            return 0.0

        cached = self._score_floor_cache.get(as_of)
        if cached is not None:
            return cached

        all_scores = []
        for sd in self._snap_dates:
            if sd > as_of:
                break
            all_scores.extend(self._monthly_scores.get(sd, {}).values())
        floor = float(np.percentile(all_scores, self.score_floor_pct * 100)) if all_scores else 0.0
        self._score_floor_cache[as_of] = floor
        return floor

    def _check_stop_loss(self, timestamp: DateType):
        """Check each position and sell if trailing stop breached.

        V13: Trailing stop — sells if price drops 3% below the highest close
        since entry (or since last rebalance). This lets winners run while
        cutting losers faster than fixed entry-based SL.
        Grace period still applies.
        """
        positions = self.get_positions()
        if not positions:
            return

        symbols = list(positions.keys())
        prices = (
            self._data_source.get_close_prices_batch(symbols, timestamp)
            if self._data_source
            else {}
        )

        for sym, pos in positions.items():
            if pos.settled_quantity <= 0:
                continue

            # Grace period: skip SL for recently entered positions
            entry_date = self._entry_dates.get(sym)
            if entry_date is not None and self.sl_grace_days > 0:
                days_held = (timestamp - entry_date).days
                if days_held <= self.sl_grace_days:
                    continue

            px = prices.get(sym)
            if px is None or px <= 0:
                continue

            # Update trailing high
            prev_high = self._position_highs.get(sym, 0)
            if px > prev_high:
                self._position_highs[sym] = px
                continue  # New high, no SL check needed

            # Check trailing stop: current price vs position high
            high = self._position_highs.get(sym)
            if high is None:
                entry = self._entry_prices.get(sym, pos.avg_cost)
                high = entry if entry > 0 else px
                self._position_highs[sym] = high

            if high > 0 and (px / high - 1) < -self.stop_loss_pct:
                self.sell(sym, pos.settled_quantity)
                self._sold_this_bar.add(sym)
                self._entry_prices.pop(sym, None)
                self._entry_dates.pop(sym, None)
                self._position_highs.pop(sym, None)
                self._sl_count_today += 1
                logger.info(
                    f"Dragon SL: {sym} {px:.2f} vs high {high:.2f} (-{(1 - px / high) * 100:.1f}%)"
                )

    def _check_market_stress(self, timestamp: DateType) -> int:
        """Predictive market stress index — loads sample DataFrames on demand.

        Returns:
            0 = normal, 1 = elevated (halve), 2 = extreme (go to cash)
        """
        if self._data_source is None:
            return 0

        universe = self._data_source.get_universe(timestamp)
        if len(universe) < 100:
            return 0

        # Sample ~30 stocks, load their DataFrames on demand
        sample_size = 30
        step = max(1, len(universe) // sample_size)
        sample = universe[::step][:sample_size]

        # Pre-load DataFrames for the sample into the cache
        for sym in sample:
            if hasattr(self._data_source, "_get_df"):
                self._data_source._get_df(sym)

        # Get today's close prices
        today_prices = self._data_source.get_close_prices_batch(sample, timestamp)

        limit_down_count = 0
        large_drop_count = 0
        valid_count = 0

        for sym in sample:
            px_today = today_prices.get(sym)
            if px_today is None or px_today <= 0:
                continue

            df_cache = getattr(self._data_source, "_df_cache", {})
            df = df_cache.get(sym)
            if df is None:
                continue

            dates = df["date"].values
            closes = df["close"].values.astype(float)
            for j in range(len(dates) - 1, 0, -1):
                if dates[j] == timestamp and closes[j - 1] > 0:
                    ret_1d = float(px_today) / float(closes[j - 1]) - 1
                    if ret_1d <= -0.095:
                        limit_down_count += 1
                    if j >= 3 and closes[j - 3] > 0:
                        ret_3d = float(px_today) / float(closes[j - 3]) - 1
                        if ret_3d <= -0.05:
                            large_drop_count += 1
                    valid_count += 1
                    break

        if valid_count < 15:
            return 0

        ld_pct = limit_down_count / valid_count
        drop_pct = large_drop_count / valid_count

        if ld_pct >= 0.12 or drop_pct >= 0.40:
            return 2
        elif ld_pct >= 0.07 or drop_pct >= 0.25:
            return 1

        return 0

    def _check_market_breadth(self, timestamp: DateType) -> bool:
        """Fast market breadth check: sample universe stocks and count limit-downs.

        Uses the DataSource cached DataFrames for O(1) prev_close lookup.
        Returns True if >threshold fraction of sampled stocks are near limit-down.
        """
        if self._data_source is None or self.market_breadth_threshold >= 1.0:
            return False

        universe = self._data_source.get_universe(timestamp)
        if len(universe) < 100:
            return False

        # Sample for speed
        sample_size = min(300, len(universe))
        step = max(1, len(universe) // sample_size)
        sample = universe[::step][:sample_size]

        prices = self._data_source.get_close_prices_batch(sample, timestamp)
        limit_down_count = 0
        limit_down_threshold = -0.095  # A-share -10% limit (with tolerance)

        for sym in sample:
            px = prices.get(sym)
            if px is None or px <= 0:
                continue
            # Try to get prev_close from the LRU DataFrame cache
            df_cache = getattr(self._data_source, "_df_cache", {})
            df = df_cache.get(sym)
            if df is not None:
                dates = df["date"].values
                closes = df["close"].values.astype(float)
                for j in range(len(dates) - 1, 0, -1):
                    if dates[j] == timestamp and closes[j - 1] > 0:
                        ret = float(px) / float(closes[j - 1]) - 1
                        if ret <= limit_down_threshold:
                            limit_down_count += 1
                        break

        if limit_down_count > 0:
            fraction = limit_down_count / len(sample)
            if fraction >= self.market_breadth_threshold:
                logger.warning(
                    f"  Market breadth: {limit_down_count}/{len(sample)} "
                    f"({fraction:.1%}) limit-down, threshold={self.market_breadth_threshold:.0%}"
                )
                return True
        return False

    def _reduce_positions(self, timestamp: DateType, keep_fraction: float):
        """Reduce all positions to keep_fraction of current quantity."""
        for sym, pos in list(self.get_positions().items()):
            if pos.settled_quantity <= 0:
                continue
            sell_qty = int(pos.settled_quantity * (1 - keep_fraction))
            sell_qty = (sell_qty // 100) * 100
            if sell_qty > 0:
                self.sell(sym, sell_qty)
                self._sold_this_bar.add(sym)
                logger.info(f"Dragon REDUCE: {sym} {sell_qty} shares (keep {keep_fraction:.0%})")

    def _get_next_break_gap(self, timestamp: DateType) -> int:
        """Return calendar days until the next trading day. 0 if no data."""
        if self._data_source is None:
            return 0
        universe = self._data_source.get_universe(timestamp)
        if not universe:
            return 0
        for sym in universe[:1]:
            self._data_source._ensure_date_index(sym)
            dates = sorted(self._data_source._date_index.get(sym, {}).keys())
            for i, d in enumerate(dates):
                if d == timestamp and i + 1 < len(dates):
                    return (dates[i + 1] - timestamp).days
        return 0

    def _go_to_cash(self, timestamp: DateType):
        """Liquidate all positions immediately."""
        for sym, pos in list(self.get_positions().items()):
            if pos.settled_quantity > 0:
                self.sell(sym, pos.settled_quantity)
                self._sold_this_bar.add(sym)
        self._entry_prices.clear()
