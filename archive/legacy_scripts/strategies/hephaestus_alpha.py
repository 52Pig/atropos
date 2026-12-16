"""
HephaestusAlpha Strategy v3 — MultiFactor Selection × AI Risk Filter

Approach: MultiFactor does the stock picking (proven +18%, -4% DD).
AI model acts ONLY as a risk filter — remove stocks with high predicted drawdown,
boost stocks with high predicted limit-up probability. No AI-based ranking.
"""

import logging
from collections import defaultdict
from datetime import date as DateType, timedelta
from typing import Optional

import numpy as np

from .base import Strategy

logger = logging.getLogger(__name__)


class HephaestusAlphaStrategy(Strategy):
    """MultiFactor alpha + AI risk filter + conviction sizing."""

    def __init__(
        self,
        top_n: int = 18,
        rebalance_days: int = 5,
        max_position_pct: float = 0.04,
        min_position_pct: float = 0.02,
        sector_cap: float = 0.25,
        cash_buffer: float = 0.10,
        stop_loss_pct: float = 0.05,
        portfolio_dd_stop: float = 0.15,
        portfolio_dd_freeze: int = 10,
        prediction_source=None,
        name: str = "HephaestusAlpha",
    ):
        super().__init__(name=name)
        self.top_n = top_n
        self.rebalance_days = rebalance_days
        self.max_position_pct = max_position_pct
        self.min_position_pct = min_position_pct
        self.sector_cap = sector_cap
        self.cash_buffer = cash_buffer
        self.stop_loss_pct = stop_loss_pct
        self.portfolio_dd_stop = portfolio_dd_stop
        self.portfolio_dd_freeze = portfolio_dd_freeze
        self.prediction_source = prediction_source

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
        self._pred_cache_loaded = False

    def on_init(self):
        logger.info(
            f"HephaestusAlpha v3: top_n={self.top_n}, rebalance={self.rebalance_days}d, "
            f"stop_loss={self.stop_loss_pct:.0%}, factors={self.factor_weights}"
        )

    def on_start(self):
        self._last_rebalance_date = None
        self._days_since_rebalance = 999
        self._preload_bars()
        self._load_predictions()

    # ========== Data Loading ==========

    def _preload_bars(self):
        if self._data_source is None:
            return
        universe = self._data_source.available_symbols()
        logger.info(f"Preloading bar data for {len(universe)} stocks...")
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
            self._bar_cache[sym] = np.column_stack([closes, volumes, amounts])
            self._bar_dates[sym] = [b.date for b in bars]
            count += 1
        self._cache_loaded = True
        logger.info(f"Preloaded {count} stocks")

    def _load_predictions(self):
        if self.prediction_source is None:
            logger.warning("No prediction_source — pure MultiFactor mode")
            return
        if not getattr(self.prediction_source, "_loaded", False):
            try:
                self.prediction_source.load()
            except Exception as e:
                logger.warning(f"Failed to load predictions: {e}")
                return
        self._pred_cache_loaded = True
        logger.info(f"Predictions loaded: {self.prediction_source.stats()}")

    # ========== Main Loop ==========

    def on_bar(self, timestamp: DateType):
        self._sold_this_bar: set[str] = set()
        pv = self.get_portfolio_value()
        if pv > self._peak_nav:
            self._peak_nav = pv
        if self._peak_nav > 0 and self.portfolio_dd_stop > 0:
            current_dd = (self._peak_nav - pv) / self._peak_nav
            if current_dd >= self.portfolio_dd_stop:
                if self._dd_frozen_until is None:
                    self._dd_frozen_until = self._advance_days(timestamp, self.portfolio_dd_freeze)
                    self._go_to_cash(timestamp)
                    logger.warning(
                        f"DD stop: {current_dd:.2%}, frozen until {self._dd_frozen_until}"
                    )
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

        # Compute MultiFactor alpha
        factor_alpha = self._compute_factor_alpha(timestamp, universe)
        if len(factor_alpha) < self.top_n:
            return

        # Apply AI risk filter: downgrade stocks with high predicted drawdown
        self._apply_ai_risk_filter(timestamp, factor_alpha)

        ranked = sorted(factor_alpha, key=factor_alpha.get, reverse=True)
        selected = ranked[: self.top_n + 5]

        target_weights = self._allocate_weights(selected, factor_alpha, timestamp)
        self._trades_today = 0
        self._rebalance(timestamp, target_weights)

        prices = self.get_current_prices()
        for sym in selected:
            if sym in prices and sym not in self._entry_prices:
                self._entry_prices[sym] = prices[sym]
        self._last_rebalance_date = timestamp

    # ========== Factor Alpha ==========

    def _compute_factor_alpha(self, timestamp: DateType, universe: list[str]) -> dict[str, float]:
        momentum = self._compute_factor(timestamp, universe, "momentum", 20)
        reversal = self._compute_factor(timestamp, universe, "reversal", 5)
        lowvol = self._compute_factor(timestamp, universe, "lowvol", 20)
        turnover = self._compute_factor(timestamp, universe, "turnover", 5)

        alpha = {}
        for sym in universe:
            m = momentum.get(sym, 0.0)
            r = reversal.get(sym, 0.0)
            lv = lowvol.get(sym, 0.0)
            to = turnover.get(sym, 0.0)
            if any(x != 0.0 for x in [m, r, lv, to]):
                alpha[sym] = (
                    self.factor_weights["momentum"] * m
                    + self.factor_weights["reversal"] * r
                    + self.factor_weights["lowvol"] * lv
                    + self.factor_weights["turnover"] * to
                )
        return alpha

    def _apply_ai_risk_filter(self, timestamp: DateType, alpha: dict[str, float]):
        """Use AI predictions to downgrade high-risk stocks and boost catalyst stocks."""
        if not self._pred_cache_loaded:
            return

        pred_date = self._get_prev_trading_day(timestamp)
        if pred_date is None:
            return

        # Build symbol mapping
        bar_to_pred = {}
        pred_symbols = []
        pred_stocks = getattr(self.prediction_source, "stocks", set())
        for sym in alpha:
            for suffix in [".SZ", ".SH", ".BJ"]:
                ps = sym + suffix
                if ps in pred_stocks:
                    bar_to_pred[sym] = ps
                    pred_symbols.append(ps)
                    break
            else:
                bar_to_pred[sym] = sym
                pred_symbols.append(sym)

        # Get AI risk signals
        dd_scores = self.prediction_source.get_target_vector(
            pred_symbols, pred_date, "pred_next_2d_7d_max_drawdown"
        )
        lu_scores = self.prediction_source.get_target_vector(
            pred_symbols, pred_date, "pred_has_limit_in_next_3d"
        )

        if not dd_scores:
            return

        dd_values = [
            dd_scores.get(bar_to_pred.get(s, s), 0.5)
            for s in alpha
            if s in bar_to_pred or s in pred_symbols
        ]
        dd_vals_clean = [v for v in dd_values if v > 0]
        if not dd_vals_clean:
            return

        dd_median = np.median(dd_vals_clean)

        for sym in list(alpha):
            pred_sym = bar_to_pred.get(sym, sym)
            dd = dd_scores.get(pred_sym, 0.5)
            lu = lu_scores.get(pred_sym, 0.0)

            # Severe penalty: stocks with DD prediction > 2x median → remove completely
            if dd > dd_median * 2.0 and dd > 0.3:
                del alpha[sym]
                continue

            # Moderate penalty: high DD prediction → reduce alpha
            if dd > dd_median * 1.5:
                alpha[sym] *= 0.5

            # Small bonus: high limit-up probability
            if lu > 0.4:
                alpha[sym] *= 1.1

    # ========== Factor Computation ==========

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

    # ========== Position Sizing ==========

    def _allocate_weights(self, selected, alpha, timestamp):
        scores = np.array([alpha[s] for s in selected], dtype=np.float64)
        shifted = scores - min(scores.min(), 0.0) + 1.0
        total = shifted.sum()
        n = len(selected)
        if total <= 0:
            return {s: (1.0 - self.cash_buffer) / n for s in selected}
        raw = shifted / total * (1.0 - self.cash_buffer)
        weights = {
            s: max(self.min_position_pct, min(self.max_position_pct, raw[i]))
            for i, s in enumerate(selected)
        }
        w_total = sum(weights.values())
        if w_total > 0:
            scale = (1.0 - self.cash_buffer) / w_total
            weights = {s: w * scale for s, w in weights.items()}
        return self._apply_sector_cap(selected, weights)

    def _apply_sector_cap(self, selected, weights):
        sector_exp = defaultdict(float)
        sector_stocks = defaultdict(list)
        for sym in selected:
            sec = sym[0] if len(sym) >= 3 and sym[0].isdigit() else "other"
            sector_exp[sec] += weights.get(sym, 0)
            sector_stocks[sec].append(sym)
        for sec, exp in sector_exp.items():
            if exp > self.sector_cap:
                for sym in sector_stocks[sec]:
                    weights[sym] *= self.sector_cap / exp
        return weights

    # ========== Helpers ==========

    def _get_prev_trading_day(self, timestamp):
        if getattr(self, "_clock", None) is not None:
            return self._clock.peek_prev()
        return None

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
        return total >= 5 and above / total >= 0.5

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
                logger.info(f"Stop loss: {sym}")
                self._entry_prices.pop(sym, None)

    def _date_index(self, dates, target):
        for i in range(len(dates) - 1, -1, -1):
            if dates[i] <= target:
                return i + 1
        return None

    def _advance_days(self, d, n):
        return d + timedelta(days=n)

    def _rebalance(self, timestamp, target_weights):
        current_positions = self.get_positions()
        prices = self.get_current_prices()
        pv = self.get_portfolio_value()
        for sym, pos in current_positions.items():
            if pos.settled_quantity <= 0:
                continue
            if sym not in target_weights and sym not in self._sold_this_bar:
                self.sell(sym, pos.settled_quantity)
                self._trades_today += 1
                self._sold_this_bar.add(sym)
        for sym, target_w in target_weights.items():
            target_value = pv * target_w
            price = prices.get(sym)
            if price is None or price <= 0:
                continue
            current_pos = current_positions.get(sym)
            current_value = current_pos.settled_quantity * price if current_pos else 0.0
            diff = target_value - current_value
            if abs(diff) < price * 100:
                continue
            if diff > 0:
                qty = int(diff / price / 100) * 100
                if qty > 0:
                    self.buy(sym, qty)
                    self._trades_today += 1
            elif diff < 0:
                qty = int(-diff / price / 100) * 100
                current_qty = current_pos.settled_quantity if current_pos else 0
                qty = min(qty, current_qty)
                if qty > 0:
                    self.sell(sym, qty)
                    self._trades_today += 1
