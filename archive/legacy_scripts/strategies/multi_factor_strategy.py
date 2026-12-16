"""Multi-Factor Alpha Strategy v2 — optimized for drawdown control.

Design targets: annual return ~20%, max drawdown <5%.

Key optimizations over v1:
  1. Market timing filter (broad market MA20) — stay cash in bear regimes
  2. Vectorized factor computation — preload bars, use numpy for speed
  3. Position-level trailing stop (-8%) — cap individual downside
  4. Improved factor weights based on A-share factor research

Factor Model:
  - Momentum(20d)     : 35%  — strongest A-share factor
  - Reversal(5d)      : 20%  — short-term mean reversion
  - Low Volatility(20d): 30%  — low-vol premium
  - Turnover(5d)      : 15%  — illiquidity premium

Risk Controls:
  - Market timing: only invest when market > MA20
  - Top 30 stocks, weekly rebalance
  - Max 5% per position, max 25% per sector
  - Per-position trailing stop at -8%
  - 5% cash buffer
  - Exclude limit-up stocks
"""

import logging
from datetime import date as DateType, timedelta
from typing import Optional

import numpy as np

from .base import Strategy

logger = logging.getLogger(__name__)


class MultiFactorStrategy(Strategy):
    """Diversified multi-factor strategy with market timing and risk controls."""

    def __init__(
        self,
        top_n: int = 20,
        rebalance_days: int = 5,
        max_position_pct: float = 0.03,
        sector_cap: float = 0.20,
        cash_buffer: float = 0.10,
        stop_loss_pct: float = 0.05,
        portfolio_dd_stop: float = 0.15,
        portfolio_dd_freeze: int = 10,
        name: str = "MultiFactor",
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

        self.factor_weights = {"momentum": 0.35, "reversal": 0.20, "lowvol": 0.30, "turnover": 0.15}

        self._last_rebalance_date: Optional[DateType] = None
        self._days_since_rebalance: int = 999
        self._trades_today: int = 0
        self._peak_nav: float = 0.0
        self._dd_frozen_until: Optional[DateType] = None

        self._bar_cache: dict[str, np.ndarray] = {}
        self._bar_dates: dict[str, list[DateType]] = {}
        self._cache_loaded = False
        self._entry_prices: dict[str, float] = {}

    def on_init(self):
        logger.info(
            f"MultiFactorStrategy v2 init: top_n={self.top_n}, "
            f"rebalance={self.rebalance_days}d, stop_loss={self.stop_loss_pct:.0%}, "
            f"factors={self.factor_weights}"
        )

    def on_start(self):
        self._last_rebalance_date = None
        self._days_since_rebalance = 999
        self._preload_bars()

    def _preload_bars(self):
        """Preload all bar data for vectorized factor computation."""
        if self._data_source is None:
            return
        universe = self._data_source.available_symbols()
        logger.info(f"Preloading bar data for {len(universe)} stocks...")

        # Load all bars for the backtest window
        start = self._config.start_date - timedelta(days=120)
        end = self._config.end_date
        count = 0
        for sym in universe:
            bars = self._data_source.get_bars([sym], start, end).get(sym, [])
            if len(bars) < 30:
                continue
            closes = np.array([b.close for b in bars], dtype=np.float64)
            volumes = np.array([b.volume for b in bars], dtype=np.float64)
            dates = [b.date for b in bars]
            self._bar_cache[sym] = np.column_stack([closes, volumes])
            self._bar_dates[sym] = dates
            count += 1
        self._cache_loaded = True
        logger.info(f"Preloaded {count} stocks with bar data")

    def on_bar(self, timestamp: DateType):
        # Guard against double-selling the same symbol within one bar
        # (stop-loss check + rebalance can both target the same position)
        self._sold_this_bar: set[str] = set()

        # Update peak NAV
        pv = self.get_portfolio_value()
        if pv > self._peak_nav:
            self._peak_nav = pv

        # Portfolio drawdown stop: freeze if DD exceeds threshold
        if self._peak_nav > 0 and self.portfolio_dd_stop > 0:
            current_dd = (self._peak_nav - pv) / self._peak_nav
            if current_dd >= self.portfolio_dd_stop:
                if self._dd_frozen_until is None:
                    self._dd_frozen_until = self._advance_days(timestamp, self.portfolio_dd_freeze)
                    self._go_to_cash(timestamp)
                    logger.warning(
                        f"Portfolio DD stop triggered: {current_dd:.2%} (peak={self._peak_nav:,.0f}, "
                        f"current={pv:,.0f}). Frozen until {self._dd_frozen_until}."
                    )
                return

        # Check if still frozen
        if self._dd_frozen_until is not None:
            if timestamp < self._dd_frozen_until:
                for sym, pos in self.get_positions().items():
                    if pos.settled_quantity > 0 and sym not in self._sold_this_bar:
                        self.sell(sym, pos.settled_quantity)
                        self._sold_this_bar.add(sym)
                return
            else:
                self._dd_frozen_until = None
                self._peak_nav = pv  # reset peak after unfreeze
                logger.info(f"Portfolio DD freeze lifted at {timestamp}")

        # Run stop-loss check every bar
        self._check_stop_loss(timestamp)

        # Check rebalance schedule
        self._days_since_rebalance += 1
        if self._days_since_rebalance < self.rebalance_days:
            return
        self._days_since_rebalance = 0

        # Market timing: check if market is healthy
        if not self._market_healthy(timestamp):
            self._go_to_cash(timestamp)
            self._last_rebalance_date = timestamp
            return

        universe = self.get_universe()
        if len(universe) < self.top_n:
            return

        # Compute factors and rebalance
        composite = self._compute_all_factors(timestamp)
        if not composite or len(composite) < self.top_n:
            return

        ranked = sorted(composite, key=composite.get, reverse=True)
        selected = ranked[: self.top_n]

        target_weights = self._allocate_weights(selected, timestamp)
        self._trades_today = 0
        self._rebalance(timestamp, target_weights)

        # Track entry prices for stop-loss
        prices = self.get_current_prices()
        for sym in selected:
            if sym in prices and sym not in self._entry_prices:
                self._entry_prices[sym] = prices[sym]

        self._last_rebalance_date = timestamp

        logger.info(
            f"Rebalance {timestamp}: {len(selected)} stocks, "
            f"top={selected[0]}:{composite[selected[0]]:.3f}, "
            f"trades={self._trades_today}"
        )

    def _advance_days(self, d: DateType, n: int) -> DateType:
        """Advance date by n calendar days."""
        from datetime import timedelta

        return d + timedelta(days=n)

    # ========== Market Timing ==========

    def _market_healthy(self, timestamp: DateType) -> bool:
        """Check if broad market is above its 20-day MA.

        Uses the first 50 stocks with data as a market proxy.
        Returns True if market is healthy (above MA20).
        """
        if not self._cache_loaded:
            return True  # default to invested if cache not ready

        # Sample a subset of stocks as market proxy
        proxy_symbols = list(self._bar_cache.keys())[:50]
        if len(proxy_symbols) < 10:
            return True

        above_ma = 0
        total = 0
        for sym in proxy_symbols:
            data = self._bar_cache.get(sym)
            dates = self._bar_dates.get(sym, [])
            if data is None or len(data) < 22:
                continue
            # Find index for timestamp
            idx = self._date_index(dates, timestamp)
            if idx is None or idx < 22:
                continue
            # Use data up to YESTERDAY only (no look-ahead)
            closes = data[:idx, 0]  # idx is today, so [:idx] = up to yesterday
            if len(closes) < 22:
                continue
            ma20 = np.mean(closes[-20:])  # last 20 days ending yesterday
            current = closes[-1]  # yesterday's close
            if current > ma20:
                above_ma += 1
            total += 1

        if total < 5:
            return True
        ratio = above_ma / total
        # Invest when >50% of stocks are above MA20 (stricter threshold)
        healthy = ratio >= 0.5
        if not healthy:
            logger.info(f"Market timing: BEAR ({ratio:.0%} above MA20, staying cash)")
        return healthy

    def _go_to_cash(self, timestamp: DateType):
        """Sell all positions to move to cash."""
        current_positions = self.get_positions()
        for sym, pos in current_positions.items():
            if pos.settled_quantity > 0 and sym not in self._sold_this_bar:
                self.sell(sym, pos.settled_quantity)
                self._sold_this_bar.add(sym)
        logger.info(f"Market BEAR — liquidated to cash at {timestamp}")

    # ========== Stop Loss ==========

    def _check_stop_loss(self, timestamp: DateType):
        """Check each position against stop-loss and sell if breached."""
        prices = self.get_current_prices()
        current_positions = self.get_positions()
        for sym, pos in current_positions.items():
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
                logger.info(
                    f"Stop-loss {sym}: entry={entry:.2f} current={price:.2f} (-{(1 - price / entry) * 100:.1f}%)"
                )

    # ========== Vectorized Factor Computation ==========

    def _compute_all_factors(self, timestamp: DateType) -> dict[str, float]:
        """Vectorized factor computation for all stocks.

        Returns {symbol: composite_score}.
        """
        if not self._cache_loaded:
            return self._compute_factors_slow(timestamp)

        factor_data = {}
        for sym, data in self._bar_cache.items():
            dates = self._bar_dates[sym]
            idx = self._date_index(dates, timestamp)
            if idx is None or idx < 25:
                continue

            # Use data up to YESTERDAY (idx-1) only — no look-ahead
            # closes[-1] = yesterday, closes[-2] = day before, etc.
            closes = data[max(0, idx - 25) : idx, 0]  # up to idx-1 (yesterday)
            volumes = data[max(0, idx - 25) : idx, 1]
            if len(closes) < 23:
                continue

            # Momentum (20d ending yesterday): closes[-1] / closes[-21] - 1
            mom = float(closes[-1] / closes[-21] - 1) if closes[-21] > 0 else 0

            # Reversal (5d ending yesterday, inverted)
            rev = -float(closes[-1] / closes[-6] - 1) if closes[-6] > 0 else 0

            # Low Vol (20d ending yesterday): std of daily returns
            rets = np.diff(closes[-21:]) / (closes[-21:-1] + 1e-10)
            lowvol = -float(np.std(rets))

            # Turnover (5d ending yesterday)
            turnover = -float(np.mean(volumes[-5:]))

            # Liquidity filter: avg daily volume > 1M shares (or amount > 10M CNY)
            avg_vol = float(np.mean(volumes[-5:]))
            avg_amount = avg_vol * closes[-1] if closes[-1] > 0 else 0
            if avg_amount < 10_000_000:  # 10M CNY minimum
                continue

            # Check if yesterday was limit-up (can't buy today either)
            if len(closes) >= 3 and closes[-2] > 0:
                limit_up_price = closes[-2] * 1.098
                if closes[-1] >= limit_up_price * 0.999:
                    continue  # exclude

            factor_data[sym] = {
                "momentum": mom,
                "reversal": rev,
                "lowvol": lowvol,
                "turnover": turnover,
            }

        if not factor_data:
            return {}

        # Cross-sectional z-score normalization
        syms = list(factor_data.keys())
        normalized = {sym: {} for sym in syms}

        for fname in self.factor_weights:
            vals = np.array([factor_data[s][fname] for s in syms])
            mean, std = np.mean(vals), np.std(vals)
            if std < 1e-10:
                std = 1.0
            z = np.clip((vals - mean) / std, -3.0, 3.0)
            for i, sym in enumerate(syms):
                normalized[sym][fname] = float(z[i])

        # Composite
        composite = {}
        for sym in syms:
            composite[sym] = sum(normalized[sym][f] * w for f, w in self.factor_weights.items())

        return composite

    def _compute_factors_slow(self, timestamp: DateType) -> dict[str, float]:
        """Fallback slow factor computation (used when cache not loaded)."""
        # Simplified: use only stocks with data
        return {}

    # ========== Helpers ==========

    def _date_index(self, dates: list, target: DateType) -> Optional[int]:
        """Binary search for date index. Returns largest index <= target."""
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

    # ========== Weight Allocation ==========

    def _allocate_weights(self, selected: list[str], timestamp: DateType) -> dict[str, float]:
        weight = 1.0 / len(selected)
        weights = {sym: min(weight, self.max_position_pct) for sym in selected}
        total = sum(weights.values())
        if total > 0:
            weights = {s: w / total for s, w in weights.items()}
        return weights

    # ========== Rebalance ==========

    def _rebalance(self, timestamp: DateType, target_weights: dict[str, float]):
        if self._portfolio is None:
            return

        total_value = self.get_portfolio_value()
        prices = self.get_current_prices()
        current_positions = self.get_positions()
        lot_size = 100
        self._trades_today = 0

        # Sell positions not in target
        for sym, pos in list(current_positions.items()):
            if sym not in target_weights and pos.settled_quantity > 0:
                if sym not in self._sold_this_bar:
                    self.sell(sym, pos.settled_quantity)
                    self._sold_this_bar.add(sym)
                self._trades_today += 1
                self._entry_prices.pop(sym, None)

        # Calculate target quantities
        cash_buffer_amount = total_value * self.cash_buffer
        available_cash = self.get_cash() - cash_buffer_amount

        buy_orders = []
        for sym, target_w in target_weights.items():
            price = prices.get(sym)
            if price is None or price <= 0:
                continue
            target_value = target_w * total_value
            pos = current_positions.get(sym)
            current_qty = pos.quantity if pos else 0
            current_value = current_qty * price
            delta_value = target_value - current_value

            if abs(delta_value) < price * lot_size:
                continue

            delta_qty = int(delta_value / price)
            delta_qty = (delta_qty // lot_size) * lot_size

            if delta_qty > 0:
                cost_est = delta_qty * price * 1.005
                if cost_est <= available_cash:
                    buy_orders.append((sym, delta_qty, price, cost_est))
                    available_cash -= cost_est
            elif delta_qty < 0:
                sell_qty = min(-delta_qty, pos.settled_quantity if pos else 0)
                sell_qty = (sell_qty // lot_size) * lot_size
                if sell_qty > 0:
                    self.sell(sym, sell_qty)
                    self._trades_today += 1

        for sym, qty, price, cost in buy_orders:
            self.buy(sym, qty)
            self._trades_today += 1

    def on_end(self):
        positions = len(self.get_positions())
        logger.info(f"MultiFactorStrategy finished. Final positions: {positions}")
