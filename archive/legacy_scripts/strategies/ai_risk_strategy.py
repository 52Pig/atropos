"""AIRiskStrategy - Full AIRiskV1 backtest strategy with all risk controls.

Matches Hermes AIRiskV1 line-by-line:
  - Hephaestus-Forge composite_score ranking -> top 15
  - Weekly rebalance (every 5 trading days), near close
  - Market timing: >45% stocks above MA20 -> invest; else -> cash
  - Portfolio DD stop: 15% -> freeze 10 trading days
  - Position stop-loss: -5%, take-profit: +8%
  - Cash buffer: 10%, max position: 8%
  - Entry price tracking for SL/TP
"""

import logging
from datetime import date as DateType, timedelta
from typing import Optional

import numpy as np

from .base import Strategy

logger = logging.getLogger(__name__)


class AIRiskStrategy(Strategy):
    """AI prediction + institutional risk controls for backtesting."""

    def __init__(
        self,
        prediction_source,
        top_n: int = 15,
        rebalance_days: int = 5,
        max_position_pct: float = 0.08,
        cash_buffer: float = 0.10,
        stop_loss_pct: float = 0.05,
        take_profit_pct: float = 0.08,
        dd_stop_pct: float = 0.15,
        dd_freeze_days: int = 10,
        market_breadth_threshold: float = 0.45,
        market_proxy_n: int = 30,
        name: str = "AIRisk",
    ):
        super().__init__(name=name)
        self.prediction_source = prediction_source
        self.top_n = top_n
        self.rebalance_days = rebalance_days
        self.max_position_pct = max_position_pct
        self.cash_buffer = cash_buffer
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.dd_stop_pct = dd_stop_pct
        self.dd_freeze_days = dd_freeze_days
        self.market_breadth_threshold = market_breadth_threshold
        self.market_proxy_n = market_proxy_n

        # State
        self._predictions = {}
        self._bar_to_pred: dict[str, str] = {}
        self._pred_to_bar: dict[str, str] = {}
        self._last_rebalance_date: Optional[DateType] = None
        self._last_tick_date: Optional[DateType] = None
        self._trading_day_count: int = 0
        self._peak_nav: float = 0.0
        self._dd_frozen_until: Optional[DateType] = None
        self._entry_prices: dict[str, float] = {}
        self._trades_today: int = 0

    def on_init(self):
        if not self.prediction_source._loaded:
            self.prediction_source.load()
        logger.info(f"Prediction data: {self.prediction_source.stats()}")
        self._build_symbol_map()
        self._load_predictions()
        logger.info(
            f"AIRiskStrategy init: top_n={self.top_n}, rebalance={self.rebalance_days}d, "
            f"stop={self.stop_loss_pct:.0%}, tp={self.take_profit_pct:.0%}, "
            f"dd_stop={self.dd_stop_pct:.0%}, freeze={self.dd_freeze_days}d"
        )

    def on_start(self):
        self._last_rebalance_date = None
        self._last_tick_date = None
        self._trading_day_count = 0
        self._peak_nav = 0.0
        self._dd_frozen_until = None
        self._entry_prices = {}

    def on_bar(self, timestamp: DateType):
        self._sold_this_bar: set[str] = set()
        today = timestamp

        # Skip non-trading days (holidays) where no price data exists.
        universe = self.get_universe()
        if not universe:
            return  # holiday / no market data

        # STRICT mode: use PREVIOUS trading day's close for all decisions.
        # On bar T, we act as if we're at T close making decisions for T+1 open.
        # We know T-1 close but should NOT use T close (it's the same bar).
        # Fill model (NextBarOpenFill) executes at T+1 open.
        yesterday = self._clock.peek_prev() if self._clock else None
        decision_date = yesterday if yesterday else today

        new_trading_day = self._last_tick_date != today
        if new_trading_day:
            self._last_tick_date = today
            if self._last_rebalance_date is None:
                self._trading_day_count = self.rebalance_days
            else:
                self._trading_day_count += 1

        # DD check using PREVIOUS day's close (strict: no same-bar close)
        pv = self._compute_current_nav(decision_date)
        if pv > self._peak_nav:
            self._peak_nav = pv

        if self._peak_nav > 0 and self.dd_stop_pct > 0:
            current_dd = (self._peak_nav - pv) / self._peak_nav
            # Diagnostic: log DD progression when it crosses key thresholds
            if current_dd >= 0.10 or (
                hasattr(self, "_last_logged_dd")
                and (self._last_logged_dd or 0) < 0.05
                and current_dd >= 0.05
            ):
                pos_count = len(self.get_positions())
                logger.warning(
                    f"[{today}] DD={current_dd:.2%} peak={self._peak_nav:,.0f} "
                    f"nav={pv:,.0f} positions={pos_count}"
                )
                self._last_logged_dd = current_dd
            if current_dd >= self.dd_stop_pct:
                if self._dd_frozen_until is None:
                    self._dd_frozen_until = today + timedelta(days=self.dd_freeze_days)
                    # Log position details before liquidating
                    positions = self.get_positions()
                    pos_details = []
                    for sym, pos in positions.items():
                        qty = (
                            pos.quantity
                            if hasattr(pos, "quantity")
                            else pos.settled_quantity
                            if hasattr(pos, "settled_quantity")
                            else 0
                        )
                        px = (
                            self._data_source.get_close_price(sym, today)
                            if self._data_source
                            else None
                        )
                        pos_details.append(f"{sym}:qty={qty} px={px}")
                    logger.warning(
                        f"[{today}] DD STOP: {current_dd:.2%} "
                        f"(peak={self._peak_nav:,.0f}, cur={pv:,.0f}, "
                        f"cash={self.get_cash():,.0f}, pos={len(positions)})"
                    )
                    for pd_detail in pos_details[:5]:
                        logger.warning(f"  {pd_detail}")
                    self._liquidate_all(today)
                return

        if self._dd_frozen_until is not None:
            if today < self._dd_frozen_until:
                return
            self._dd_frozen_until = None
            self._peak_nav = pv
            logger.info(f"[{today}] DD freeze lifted")

        self._check_stop_loss_take_profit(decision_date)

        if self._trading_day_count < self.rebalance_days:
            return

        if not self._market_healthy(today):
            self._liquidate_all(today)
            self._trading_day_count = 0
            self._last_rebalance_date = today
            logger.info(f"[{today}] BEAR market - cash")
            return

        pred_date = self._get_prev_trading_day(today)
        if pred_date is None:
            return

        day_preds = self._predictions.get(pred_date, {})
        if not day_preds:
            return

        universe = self.get_universe()
        scored = {}
        for bar_sym in universe:
            ps = self._bar_to_pred.get(bar_sym)
            if ps and ps in day_preds:
                scored[bar_sym] = day_preds[ps]

        if not scored:
            return

        ranked = sorted(scored.items(), key=lambda x: x[1], reverse=True)
        selected = [code for code, _ in ranked[: self.top_n]]
        weight = (1.0 - self.cash_buffer) / len(selected)

        logger.info(
            f"[{today}] Rebalance: {len(selected)} stocks, "
            f"top={selected[0]}:{scored.get(selected[0], 0):.1f}"
        )

        self._rebalance(decision_date, selected, weight)
        self._trading_day_count = 0
        self._last_rebalance_date = today

    def _build_symbol_map(self):
        pred_stocks = self.prediction_source.stocks
        self._bar_to_pred.clear()
        self._pred_to_bar.clear()
        for ps in pred_stocks:
            bar_sym = ps.replace(".SZ", "").replace(".SH", "").replace(".BJ", "")
            self._bar_to_pred[bar_sym] = ps
            self._pred_to_bar[ps] = bar_sym
        logger.info(f"Symbol map: {len(self._bar_to_pred)} mappings")

    def _load_predictions(self):
        for d in self.prediction_source._all_dates:
            day_data = self.prediction_source._predictions.get(d, {})
            self._predictions[d] = {
                code: info.get("composite_score", 0.0) for code, info in day_data.items()
            }
        dates = sorted(self._predictions.keys())
        if dates:
            logger.info(f"Predictions: {len(dates)} dates ({dates[0]}~{dates[-1]})")

    def _market_healthy(self, today: DateType) -> bool:
        universe = self.get_universe()
        if len(universe) < 50:
            return True
        pred_date = self._get_prev_trading_day(today)
        if pred_date is None:
            return True
        day_preds = self._predictions.get(pred_date, {})
        if not day_preds:
            return True
        scored_bars = {}
        for bar_sym in universe:
            ps = self._bar_to_pred.get(bar_sym)
            if ps and ps in day_preds:
                scored_bars[bar_sym] = day_preds[ps]
        if not scored_bars:
            return True
        ranked = sorted(scored_bars.items(), key=lambda x: x[1], reverse=True)
        proxy_codes = [c for c, _ in ranked[: self.market_proxy_n]]
        above = total = 0
        for bar_sym in proxy_codes:
            closes = self._get_recent_closes(bar_sym, today, days=22)
            if len(closes) < 22:
                continue
            ma20 = float(np.mean(closes[-21:-1]))
            if closes[-2] > ma20:
                above += 1
            total += 1
        if total < 5:
            return True
        healthy = above / total >= self.market_breadth_threshold
        if not healthy:
            logger.info(f"[{today}] BEAR: {above}/{total} above MA20")
        return healthy

    def _get_recent_closes(self, symbol: str, end_date: DateType, days: int = 22):
        if self._data_source is None:
            return []
        bars = self._data_source.get_bars([symbol], end_date - timedelta(days=days * 2), end_date)
        symbol_bars = bars.get(symbol, [])
        return [b.close for b in symbol_bars if b.close > 0][-days:]

    def _check_stop_loss_take_profit(self, today: DateType):
        positions = self.get_positions()
        if not positions:
            return
        for sym, pos in positions.items():
            quantity = (
                pos.quantity
                if hasattr(pos, "quantity")
                else pos.settled_quantity
                if hasattr(pos, "settled_quantity")
                else 0
            )
            if quantity <= 0:
                continue
            price = self._data_source.get_close_price(sym, today) if self._data_source else None
            if price is None or price <= 0:
                continue
            entry = self._entry_prices.get(sym)
            if entry is None:
                self._entry_prices[sym] = price
                continue
            if entry <= 0:
                continue
            ret = price / entry - 1
            if sym in self._sold_this_bar:
                continue
            if ret < -self.stop_loss_pct:
                self.sell(sym, quantity)
                self._sold_this_bar.add(sym)
                self._entry_prices.pop(sym, None)
                self._trades_today += 1
                logger.info(f"[{today}] STOP-LOSS {sym}: {ret:+.1%}")
            elif ret > self.take_profit_pct:
                self.sell(sym, quantity)
                self._sold_this_bar.add(sym)
                self._entry_prices.pop(sym, None)
                self._trades_today += 1
                logger.info(f"[{today}] TAKE-PROFIT {sym}: {ret:+.1%}")

    def _rebalance(self, today: DateType, selected: list[str], weight: float):
        positions = self.get_positions()
        pv = self._compute_current_nav(today)
        cash = self.get_cash()
        if pv <= 0:
            return
        all_syms = list(set(list(positions.keys()) + selected))
        prices = {}
        for sym in all_syms:
            p = self._data_source.get_close_price(sym, today) if self._data_source else None
            if p is not None and p > 0:
                prices[sym] = p
        lot = 100
        available = max(0, cash - pv * self.cash_buffer)
        self._trades_today = 0
        for sym, pos in list(positions.items()):
            quantity = (
                pos.quantity
                if hasattr(pos, "quantity")
                else pos.settled_quantity
                if hasattr(pos, "settled_quantity")
                else 0
            )
            if sym not in selected and quantity > 0 and sym not in self._sold_this_bar:
                price = prices.get(sym)
                if price is None:
                    continue
                self.sell(sym, quantity)
                self._sold_this_bar.add(sym)
                self._entry_prices.pop(sym, None)
                available += quantity * price * 0.995
                self._trades_today += 1
        for sym in selected:
            price = prices.get(sym)
            if price is None:
                continue
            pos = positions.get(sym)
            cur_qty = (
                pos.quantity
                if pos and hasattr(pos, "quantity")
                else pos.settled_quantity
                if pos and hasattr(pos, "settled_quantity")
                else 0
            )
            if cur_qty is None:
                cur_qty = 0
            target_value = weight * pv
            current_value = cur_qty * price
            delta_value = target_value - current_value
            if abs(delta_value) < price * lot * 2:
                continue
            delta_qty = int(delta_value / price)
            delta_qty = (delta_qty // lot) * lot
            if delta_qty > 0:
                max_qty = int(pv * self.max_position_pct / price)
                max_qty = (max_qty // lot) * lot
                delta_qty = min(delta_qty, max_qty - cur_qty)
                if delta_qty <= 0:
                    continue
                cost = delta_qty * price * 1.005
                if cost <= available:
                    self.buy(sym, delta_qty)
                    self._entry_prices[sym] = price
                    available -= cost
                    self._trades_today += 1
            elif delta_qty < 0:
                sell_qty = min(-delta_qty, cur_qty)
                sell_qty = (sell_qty // lot) * lot
                if sell_qty > 0:
                    self.sell(sym, sell_qty)
                    self._trades_today += 1

    def _liquidate_all(self, today: DateType):
        positions = self.get_positions()
        for sym, pos in positions.items():
            quantity = (
                pos.quantity
                if hasattr(pos, "quantity")
                else pos.settled_quantity
                if hasattr(pos, "settled_quantity")
                else 0
            )
            if quantity > 0 and sym not in self._sold_this_bar:
                self.sell(sym, quantity)
                self._sold_this_bar.add(sym)
        self._entry_prices.clear()

    def _get_prev_trading_day(self, today: DateType) -> Optional[DateType]:
        dates = sorted([d for d in self._predictions if d < today])
        return dates[-1] if dates else None

    def _compute_current_nav(self, today: DateType) -> float:
        """Compute NAV: cash + sum(position × today's close price).
        Assumes today is a valid trading day with price data available."""
        cash = self.get_cash()
        positions = self.get_positions()
        nav = cash
        for sym, pos in positions.items():
            quantity = (
                pos.quantity
                if hasattr(pos, "quantity")
                else pos.settled_quantity
                if hasattr(pos, "settled_quantity")
                else 0
            )
            if quantity <= 0:
                continue
            price = self._data_source.get_close_price(sym, today) if self._data_source else None
            if price is not None and price > 0:
                nav += quantity * price
        return nav

    def on_end(self):
        logger.info(f"AIRiskStrategy finished. Final positions: {len(self.get_positions())}")
