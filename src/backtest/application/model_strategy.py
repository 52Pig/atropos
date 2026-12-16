"""ModelBasedStrategy: converts prediction model scores into trading signals.

Uses the Hephaestus-Forge MultiTargetPredictor composite_score (or custom
weighted combination of prediction targets) as an alpha signal for daily
stock ranking and portfolio construction.

Strategy flow:
1. On each bar, get the alpha vector (composite_score per stock) from PredictionDataSource
2. Filter stocks below score_threshold
3. Rank and select top K stocks
4. Compute target weights (equal-weight or alpha-proportional)
5. Generate sell orders for stocks no longer in top K
6. Generate buy orders for new top K stocks
"""

import logging
from datetime import date as DateType
from typing import Optional

from engine.event import EventType
from engine.strategy import Strategy

logger = logging.getLogger(__name__)


class ModelBasedStrategy(Strategy):
    """Daily top-K strategy driven by model composite_score.

    Each day:
    - Ranks all stocks by composite_score (higher = better)
    - Selects top K stocks above min_score threshold
    - Equal-weights or alpha-weights across selected stocks
    - Sells positions that drop out of top K
    - Buys new positions that enter top K

    Supports optional rebalance frequency: daily, weekly, monthly.

    Handles symbol format mismatch between predictions ("000001.SZ") and
    bar data ("000001") through automatic mapping.
    """

    def __init__(
        self,
        prediction_source,
        top_k: int = 50,
        min_score: float = 50.0,
        rebalance_frequency: str = "daily",
        weighting: str = "equal",  # "equal" | "alpha_proportional"
        score_column: str = "composite_score",  # which prediction column to rank by
        max_position_pct: float = 1.0,
        max_sector_pct: float = 1.0,
        position_sizing_buffer: float = 0.90,
        missing_prediction_policy: str = "halt",
        prediction_timing_mode: str = "legacy_previous_session",
        name: str = "ModelBased",
    ):
        super().__init__(name=name)
        self.prediction_source = prediction_source
        self.top_k = top_k
        self.min_score = min_score
        self.rebalance_frequency = rebalance_frequency
        self.weighting = weighting
        self.score_column = score_column  # e.g. "pred_next_2d_rank_score"
        self.max_position_pct = max_position_pct
        self.max_sector_pct = max_sector_pct
        if not 0 < position_sizing_buffer <= 1:
            raise ValueError("position_sizing_buffer must be in (0, 1]")
        self.position_sizing_buffer = position_sizing_buffer
        if missing_prediction_policy not in {"halt", "hold", "liquidate"}:
            raise ValueError("missing_prediction_policy must be halt, hold, or liquidate")
        self.missing_prediction_policy = missing_prediction_policy
        self.prediction_timing_mode = prediction_timing_mode

        self._last_rebalance_date: Optional[DateType] = None
        self._target_symbols: list[str] = []  # bar-format symbols (current holdings)
        self._target_weights: dict[str, float] = {}
        self._trades_today: int = 0

        # Symbol mapping: bar_symbol ("000001") <-> pred_symbol ("000001.SZ")
        self._bar_to_pred: dict[str, str] = {}
        self._pred_to_bar: dict[str, str] = {}

    def on_init(self):
        logger.info(
            f"ModelBasedStrategy init: top_k={self.top_k}, "
            f"min_score={self.min_score}, rebalance={self.rebalance_frequency}, "
            f"weighting={self.weighting}, score_column={self.score_column}"
        )
        if not self.prediction_source._loaded:
            self.prediction_source.load()
        logger.info(f"Prediction data: {self.prediction_source.stats()}")

        self._build_symbol_map()

    def _build_symbol_map(self):
        """Build bidirectional mapping between bar symbols and prediction symbols.

        Prediction symbols look like "000001.SZ", "600000.SH"
        Bar data symbols look like "000001", "600000"
        """
        pred_stocks = self.prediction_source.stocks
        self._bar_to_pred.clear()
        self._pred_to_bar.clear()

        for ps in pred_stocks:
            # Strip exchange suffix to get bar symbol
            bar_sym = ps.replace(".SZ", "").replace(".SH", "").replace(".BJ", "")
            self._bar_to_pred[bar_sym] = ps
            self._pred_to_bar[ps] = bar_sym

        # Also add raw symbol if different
        for ps in pred_stocks:
            if ps not in self._pred_to_bar:
                self._pred_to_bar[ps] = ps
                self._bar_to_pred[ps] = ps

        logger.info(f"Symbol map built: {len(self._bar_to_pred)} prediction->bar mappings")

    def on_start(self):
        self._last_rebalance_date = None

    def snapshot(self) -> dict:
        return {
            "last_rebalance_date": self._last_rebalance_date.isoformat()
            if self._last_rebalance_date
            else None,
            "target_symbols": list(self._target_symbols),
            "target_weights": dict(self._target_weights),
        }

    def restore(self, state: dict) -> None:
        value = state.get("last_rebalance_date")
        self._last_rebalance_date = DateType.fromisoformat(value) if value else None
        self._target_symbols = list(state.get("target_symbols", []))
        self._target_weights = {
            str(symbol): float(weight) for symbol, weight in state.get("target_weights", {}).items()
        }

    def on_bar(self, timestamp: DateType):
        # Check if we should rebalance today
        if not self._should_rebalance(timestamp):
            return

        # The engine invokes after-close strategies during settlement, so a
        # same-day after-close row is safe and is executed on the next bar.
        # Before-open/legacy modes are evaluated at the start of the session
        # and use the prior observed prediction date.
        pred_date = self._get_prediction_date(timestamp)
        if pred_date is None:
            # The first simulation session has no prior-session signal by
            # construction. Treat it as a warm-up boundary rather than
            # applying the missing-data policy before any position exists.
            prediction_dates = self.prediction_source.dates
            if (
                self._last_rebalance_date is None
                and prediction_dates
                and timestamp <= prediction_dates[0]
            ):
                logger.debug("No prior prediction for initial session %s; warming up", timestamp)
                return
            self._handle_missing_predictions(
                timestamp,
                None,
                f"No usable prediction date for {timestamp}",
            )
            return

        universe = self.get_universe()
        if not universe:
            logger.debug(f"No universe at {timestamp}")
            return

        # Step 1: Get alpha scores from prediction source.  Missing rows are
        # excluded explicitly; treating them as zero creates phantom signals
        # whenever a prediction file has a date or symbol gap.
        # Map bar symbols to prediction symbols for lookup
        pred_symbols = []
        bar_to_pred_local = {}
        for bar_sym in universe:
            ps = self._bar_to_pred.get(bar_sym)
            if ps is not None:
                pred_symbols.append(ps)
                bar_to_pred_local[bar_sym] = ps

        if not pred_symbols:
            message = (
                f"No prediction-to-bar symbol mapping at {timestamp}; "
                f"bar symbols (first 5): {universe[:5]}, "
                f"map size: {len(self._bar_to_pred)}"
            )
            self._handle_missing_predictions(timestamp, pred_date, message)
            return

        # Look up alpha using prediction-format symbols for pred_date (T-1)
        if not any(self._prediction_usable(ps, pred_date, timestamp) for ps in pred_symbols):
            self._handle_missing_predictions(
                timestamp,
                pred_date,
                f"No usable predictions for {pred_date} at {timestamp}",
            )
            return
        missing_held = []
        for held_symbol in self.get_positions():
            pred_symbol = self._bar_to_pred.get(held_symbol)
            if pred_symbol is None or not self._prediction_usable(
                pred_symbol, pred_date, timestamp
            ):
                missing_held.append(held_symbol)
        if missing_held:
            message = (
                f"Missing predictions for held symbols on {pred_date}: "
                f"{', '.join(sorted(missing_held))}"
            )
            if self.missing_prediction_policy == "halt":
                logger.error("%s; halting strategy", message)
                if self._bus is not None:
                    self._bus.push_new(EventType.STOP, timestamp, message)
                return
            if self.missing_prediction_policy == "hold":
                logger.warning("%s; holding existing positions", message)
                return
            logger.warning("%s; liquidating missing holdings", message)
            if self._broker is not None:
                for symbol in missing_held:
                    self._broker.cancel_symbol_orders(
                        symbol, "cancelled because prediction is missing"
                    )
        if self.score_column == "composite_score":
            alpha_pred = self.prediction_source.get_alpha_vector(pred_symbols, pred_date)
        else:
            alpha_pred = {
                ps: self.prediction_source.get_prediction(ps, pred_date, self.score_column)
                for ps in pred_symbols
            }

        # Map alpha back to bar symbols
        alpha_bar: dict[str, float] = {}
        for bar_sym, pred_sym in bar_to_pred_local.items():
            if self._prediction_usable(pred_sym, pred_date, timestamp):
                score = alpha_pred.get(pred_sym)
                if score is not None:
                    try:
                        import math

                        if math.isfinite(float(score)):
                            alpha_bar[bar_sym] = float(score)
                    except (TypeError, ValueError):
                        pass

        # Step 2: Filter by minimum score
        candidates = {sym: score for sym, score in alpha_bar.items() if score >= self.min_score}

        if not candidates:
            logger.info(
                f"No stocks above threshold {self.min_score} at {timestamp}. "
                f"Universe: {len(universe)}, with predictions: {len(pred_symbols)}, "
                f"max score: {max(alpha_bar.values()) if alpha_bar else 0:.1f}"
            )

        # Step 3: Rank and select top K
        ranked = sorted(candidates, key=candidates.get, reverse=True)
        selected = ranked[: self.top_k]

        # Step 4: Compute target weights
        weights = self._compute_weights(selected, candidates, timestamp)

        # Step 5: Execute rebalance
        timing_symbol = next(iter(bar_to_pred_local.values()), "")
        timing = (
            self.prediction_source.get_timing_metadata(timing_symbol, pred_date)
            if timing_symbol
            else {}
        )
        self._current_prediction_date = pred_date
        self._current_feature_cutoff_date = timing.get("feature_cutoff_date", pred_date)
        self._current_prediction_timestamp = timing.get("prediction_timestamp")
        self._current_feature_cutoff_timestamp = timing.get("feature_cutoff_timestamp")
        self._current_earliest_fill_timestamp = timing.get("earliest_fill_timestamp")
        self._current_earliest_fill_date = timing.get("earliest_fill_date")
        self._current_timing_by_symbol = {
            bar_sym: self.prediction_source.get_timing_metadata(pred_sym, pred_date)
            for bar_sym, pred_sym in bar_to_pred_local.items()
            if self._prediction_usable(pred_sym, pred_date, timestamp)
        }
        try:
            self._rebalance(timestamp, weights)
        finally:
            self._current_prediction_date = None
            self._current_feature_cutoff_date = None
            self._current_prediction_timestamp = None
            self._current_feature_cutoff_timestamp = None
            self._current_earliest_fill_timestamp = None
            self._current_earliest_fill_date = None
            self._current_timing_by_symbol = {}

        self._last_rebalance_date = timestamp
        self._target_symbols = selected
        self._target_weights = weights

        logger.info(
            f"Rebalance {timestamp}: {len(selected)} stocks, "
            f"top={selected[0] if selected else '?'}:{candidates.get(selected[0], 0) if selected else 0:.1f}, "
            f"trades={self._trades_today}"
        )

    def _handle_missing_predictions(
        self,
        timestamp: DateType,
        prediction_date: Optional[DateType],
        message: str,
    ) -> None:
        """Apply the configured policy when a rebalance has no signal data.

        The old implementation treated an empty prediction day as an implicit
        hold regardless of configuration.  That is unsafe for a production
        run: ``halt`` must stop before another order is generated and
        ``liquidate`` must actively remove settled positions.
        """
        if self.missing_prediction_policy == "halt":
            logger.error("%s; halting strategy", message)
            if self._bus is not None:
                self._bus.push_new(EventType.STOP, timestamp, message)
            return
        if self.missing_prediction_policy == "hold":
            logger.warning("%s; holding existing positions", message)
            return

        logger.warning("%s; liquidating settled holdings", message)
        if self._broker is not None:
            self._broker.cancel_all_orders("cancelled because predictions are missing")
        self._current_prediction_date = prediction_date
        try:
            self._rebalance(timestamp, {})
        finally:
            self._current_prediction_date = None
        self._last_rebalance_date = timestamp
        self._target_symbols = []
        self._target_weights = {}

    def _get_prev_trading_day(self, timestamp: DateType):
        """Get the previous trading day for prediction lookup.

        Model predictions for date D are based on D's after-close features
        and should be executed at D+1 close. So on bar at date T, we look up
        predictions from T-1 to decide what to buy/sell at T close.
        """
        # Prediction files may begin before the requested backtest window and
        # may omit exchange sessions.  Use the latest actual prediction date
        # strictly before today's bar, rather than synthesizing a weekday or
        # limiting the lookup to sessions inside the backtest range.
        if self._clock is not None:
            expected = self._clock.peek_prev()
            if expected is not None:
                return expected
            # At the first backtest bar, a prediction generated before the
            # configured window is valid and should be allowed as warm-up.
            earlier = [d for d in self.prediction_source.dates if d < timestamp]
            return earlier[-1] if earlier else None
        # Fallback: use calendar
        from utils.calendar import AShareCalendar

        cal = AShareCalendar()
        return cal.prev_trading_day(timestamp)

    def _get_prediction_date(self, timestamp: DateType):
        if self.prediction_timing_mode == "after_close":
            dates = self.prediction_source.available_prediction_dates(timestamp, mode="after_close")
            # ``on_bar`` is the end-of-session decision callback for this
            # mode. A prediction generated after today's close is therefore
            # the signal for the next bar. Never fall back to an older row:
            # an absent current-session row is a real prediction gap.
            return timestamp if timestamp in dates else None
        return self._get_prev_trading_day(timestamp)

    def _prediction_usable(self, symbol: str, pred_date: DateType, signal_date: DateType) -> bool:
        if not self.prediction_source.has_prediction(symbol, pred_date):
            return False
        metadata = self.prediction_source.get_timing_metadata(symbol, pred_date)
        if metadata.get("feature_cutoff_date") and metadata["feature_cutoff_date"] > signal_date:
            return False
        if (
            metadata.get("prediction_available_date")
            and metadata["prediction_available_date"] > signal_date
        ):
            return False
        if self.prediction_timing_mode != "after_close" and pred_date >= signal_date:
            return False
        return True

    def _should_rebalance(self, timestamp: DateType) -> bool:
        if self._last_rebalance_date is None:
            return True

        if self.rebalance_frequency == "daily":
            return True
        elif self.rebalance_frequency == "weekly":
            return (timestamp - self._last_rebalance_date).days >= 5
        elif self.rebalance_frequency == "monthly":
            return timestamp.month != self._last_rebalance_date.month
        elif self.rebalance_frequency == "quarterly":
            return timestamp.month != self._last_rebalance_date.month and timestamp.month in (
                1,
                4,
                7,
                10,
            )
        return True

    def _compute_weights(
        self, selected: list[str], alpha: dict[str, float], timestamp: Optional[DateType] = None
    ) -> dict[str, float]:
        if self.weighting == "equal":
            w = 1.0 / len(selected) if selected else 0.0
            weights = {s: min(w, self.max_position_pct) for s in selected}
        elif self.weighting == "alpha_proportional":
            total = sum(alpha.get(s, 0) for s in selected)
            if total > 0:
                weights = {s: min(alpha.get(s, 0) / total, self.max_position_pct) for s in selected}
            else:
                weights = {s: min(1.0 / len(selected), self.max_position_pct) for s in selected}
        else:
            w = 1.0 / len(selected) if selected else 0.0
            weights = {s: min(w, self.max_position_pct) for s in selected}

        # Sector caps are applied after the per-position cap.  Scaling a sector
        # down can leave cash idle, which is preferable to silently violating a
        # configured concentration limit.
        if timestamp is not None and self._data_source is not None and self.max_sector_pct < 1.0:
            sectors: dict[str, list[str]] = {}
            for symbol in weights:
                sector = self._data_source.get_sector(symbol, timestamp)
                if not sector:
                    continue
                sectors.setdefault(sector, []).append(symbol)
            for symbols in sectors.values():
                total = sum(weights[s] for s in symbols)
                if total > self.max_sector_pct and total > 0:
                    scale = self.max_sector_pct / total
                    for symbol in symbols:
                        weights[symbol] *= scale
        return weights

    def _rebalance(self, timestamp: DateType, target_weights: dict[str, float]):
        """Execute rebalance: sell removed positions, buy new positions."""
        if self._portfolio is None:
            return

        total_value = self.get_portfolio_value()
        prices = self.get_current_prices()
        current_positions = self.get_positions()
        lot_size = getattr(self._config, "lot_size", 100) if self._config else 100

        self._trades_today = 0

        # Step 1: Sell positions not in target
        for sym, pos in current_positions.items():
            if sym not in target_weights and pos.settled_quantity > 0:
                self.sell(sym, pos.settled_quantity)
                self._trades_today += 1

        # Step 2: Adjust existing positions to target weights
        cash_available = self.get_cash()

        # First pass: calculate buy deltas, and reduce positions that are now overweight
        buy_orders = []
        total_buy_value = 0.0
        for sym, target_w in target_weights.items():
            price = prices.get(sym)
            if price is None or price <= 0:
                continue

            # Size from the mark used for the signal, then reserve room for a
            # next-bar price gap and lot rounding.  The risk limit remains a
            # hard post-fill stop; this buffer prevents routine overshoots
            # from reaching that stop.
            target_value = target_w * total_value * self.position_sizing_buffer
            pos = current_positions.get(sym)
            current_qty = pos.quantity if pos else 0
            current_value = current_qty * price

            delta_value = target_value - current_value
            if delta_value <= 0:
                if delta_value < 0 and pos is not None and pos.settled_quantity > 0:
                    sell_qty = int(-delta_value / price)
                    sell_qty = (sell_qty // lot_size) * lot_size
                    sell_qty = min(sell_qty, pos.settled_quantity)
                    if sell_qty > 0:
                        self.sell(sym, sell_qty)
                        self._trades_today += 1
                continue

            delta_qty = int(delta_value / price)
            delta_qty = (delta_qty // lot_size) * lot_size

            if delta_qty > 0:
                buy_orders.append((sym, delta_qty, price))
                total_buy_value += delta_qty * price

        # Check cash sufficiency
        if total_buy_value > cash_available and total_buy_value > 0:
            scale = (cash_available * 0.95) / total_buy_value  # 5% buffer
            # Scale down all buys proportionally
            for i, (sym, qty, price) in enumerate(buy_orders):
                new_qty = int(qty * scale)
                new_qty = (new_qty // lot_size) * lot_size
                if new_qty > 0:
                    buy_orders[i] = (sym, new_qty, price)

        # Submit buy orders
        for sym, qty, price in buy_orders:
            self.buy(sym, qty)
            self._trades_today += 1

    def on_end(self):
        logger.info(f"ModelBasedStrategy finished. Final positions: {len(self.get_positions())}")
