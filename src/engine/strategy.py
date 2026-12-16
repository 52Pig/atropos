"""Strategy base class with lifecycle hooks and convenience methods.

Subclass Strategy and override lifecycle hooks to implement trading logic.
"""

from abc import ABC
from datetime import date as DateType, datetime, time
from typing import Optional

from execution.order import Order, OrderType, OrderSide
from engine.event import EventType


class Strategy(ABC):
    """Base class for all trading strategies.

    Lifecycle:
        on_init() -> on_start() -> [loop over bars: on_bar() -> on_signal()
        -> on_fill() -> on_settle()] -> on_end()
    """

    def __init__(self, name: str = ""):
        self.name = name or self.__class__.__name__
        self._context = None
        self._bus = None
        self._portfolio = None
        self._data_source = None
        self._broker = None
        self._clock = None
        self._config = None
        self._current_prediction_date = None
        self._current_feature_cutoff_date = None
        self._current_prediction_timestamp = None
        self._current_feature_cutoff_timestamp = None
        self._current_earliest_fill_timestamp = None
        self._current_earliest_fill_date = None
        # Model strategies may carry different timing metadata per symbol.
        # The mapping is optional so custom strategies keep the old API.
        self._current_timing_by_symbol: dict[str, dict] = {}

    # --- Called by the engine to wire dependencies ---

    def _wire(self, context) -> None:
        self._context = context
        self._bus = context.bus
        self._portfolio = context.portfolio
        self._data_source = context.data_source
        self._broker = context.broker
        self._clock = context.clock
        self._config = context.config

    # --- Lifecycle hooks (override in subclass) ---

    def on_init(self) -> None:
        """Called once when the strategy is registered with the engine."""
        pass

    def on_start(self) -> None:
        """Called before the first bar."""
        pass

    def on_bar(self, timestamp: DateType) -> None:
        """Called on every bar period. Implement signal generation here.

        Default: no-op. Subclasses must override or implement on_signal.
        """
        pass

    def on_signal(self, timestamp: DateType, signal) -> None:
        """Called when a SIGNAL event is generated. Override for signal-driven strategies."""
        pass

    def on_fill(self, fill) -> None:
        """Called when one of this strategy's orders is filled."""
        pass

    def on_order_rejected(self, order: Order, reason: str) -> None:
        """Called when an order is rejected by the broker."""
        pass

    def on_settle(self, timestamp: DateType) -> None:
        """Called at end-of-day settlement, after mark-to-market."""
        pass

    def on_end(self) -> None:
        """Called after the last bar, before final analysis."""
        pass

    def required_market_symbols(self, timestamp: DateType) -> Optional[list[str]]:
        """Return a narrow market-data scope for strategies that need it.

        ``None`` keeps the historical full-universe event payload. A target
        strategy can return only symbols needed for pending fills, valuation,
        and the current target, without changing event ordering or execution
        semantics.
        """
        del timestamp
        return None

    def snapshot(self) -> dict:
        """Return strategy state needed to resume a run."""
        return {}

    def restore(self, state: dict) -> None:
        """Restore state produced by :meth:`snapshot`."""
        del state

    # --- Convenience methods (call from lifecycle hooks) ---

    def buy(
        self,
        symbol: str,
        quantity: int,
        order_type: OrderType = OrderType.MARKET,
        limit_price: Optional[float] = None,
    ) -> Optional[Order]:
        """Submit a buy order."""
        return self._submit_order(OrderSide.BUY, symbol, quantity, order_type, limit_price)

    def sell(
        self,
        symbol: str,
        quantity: int,
        order_type: OrderType = OrderType.MARKET,
        limit_price: Optional[float] = None,
    ) -> Optional[Order]:
        """Submit a sell order."""
        return self._submit_order(OrderSide.SELL, symbol, quantity, order_type, limit_price)

    def _submit_order(
        self,
        side: OrderSide,
        symbol: str,
        quantity: int,
        order_type: OrderType,
        limit_price: Optional[float],
    ) -> Optional[Order]:
        if quantity <= 0:
            return None
        if self._broker is None:
            return None

        # Stable intent identity is required for restart/retry idempotency.
        # The internal ORD... identifier is intentionally process-local; live
        # adapters use this client id to recognize a previously submitted
        # intent after a timeout or process restart.
        intent_date = self.get_current_date().isoformat()
        prediction_date = (
            self._current_prediction_date.isoformat()
            if self._current_prediction_date is not None
            else intent_date
        )
        client_order_id = (
            f"{self.name}:{intent_date}:{prediction_date}:"
            f"{side.name.lower()}:{symbol}:{quantity}:"
            f"{order_type.name.lower()}:{limit_price if limit_price is not None else 'market'}"
        )

        timing = self._current_timing_by_symbol.get(symbol, {})
        prediction_timestamp = timing.get(
            "prediction_timestamp", self._current_prediction_timestamp
        )
        feature_cutoff_timestamp = timing.get(
            "feature_cutoff_timestamp", self._current_feature_cutoff_timestamp
        )
        earliest_fill_date = timing.get("earliest_fill_date", self._current_earliest_fill_date)
        earliest_fill_timestamp = timing.get(
            "earliest_fill_timestamp", self._current_earliest_fill_timestamp
        )
        prediction_date_value = timing.get("prediction_date", self._current_prediction_date)
        feature_cutoff_date_value = timing.get(
            "feature_cutoff_date", self._current_feature_cutoff_date
        )
        # Keep signal generation and broker submission distinct. An
        # after-close prediction is submitted immediately after it is
        # generated; a previous-session prediction is submitted at the
        # current session's open. Custom strategies without a prediction
        # timestamp use the current session's decision time for both fields.
        current_date = self.get_current_date()
        if prediction_timestamp is None:
            signal_timestamp = datetime.combine(current_date, time(15, 0))
            submit_timestamp = signal_timestamp
        elif prediction_timestamp.date() == current_date:
            signal_timestamp = prediction_timestamp
            submit_timestamp = prediction_timestamp
        else:
            signal_timestamp = prediction_timestamp
            submit_timestamp = datetime.combine(current_date, time(9, 30))

        order = self._broker.order_manager.submit(
            symbol=symbol,
            side=side,
            quantity=quantity,
            order_type=order_type,
            limit_price=limit_price,
            timestamp=current_date,
            strategy_name=self.name,
            signal_timestamp=signal_timestamp,
            submit_timestamp=submit_timestamp,
            earliest_fill_date=(
                earliest_fill_date or (self._clock.peek_next() if self._clock is not None else None)
            ),
            earliest_fill_timestamp=(
                earliest_fill_timestamp
                or (
                    datetime.combine(self._clock.peek_next(), time(9, 30))
                    if self._clock is not None and self._clock.peek_next() is not None
                    else None
                )
            ),
            prediction_timestamp=prediction_timestamp,
            feature_cutoff_timestamp=feature_cutoff_timestamp,
            prediction_date=prediction_date_value,
            feature_cutoff_date=feature_cutoff_date_value,
            client_order_id=client_order_id,
        )

        if self._bus is not None:
            self._bus.push_new(EventType.ORDER_SUBMIT, self.get_current_date(), order)

        return order

    def cancel(self, order_id: str) -> None:
        if self._bus is not None:
            self._bus.push_new(EventType.ORDER_CANCEL, self.get_current_date(), order_id)

    def get_position(self, symbol: str):
        if self._portfolio:
            return self._portfolio.get_position(symbol)
        return None

    def get_positions(self) -> dict:
        if self._portfolio:
            return self._portfolio.active_positions()
        return {}

    def get_universe(self) -> list[str]:
        if self._data_source:
            configured = getattr(self._config, "universe", None) if self._config else None
            if configured is not None:
                d = self.get_current_date()
                return [s for s in configured if self._data_source.has_data(s, d)]
            return self._data_source.get_universe(self.get_current_date())
        return []

    def get_current_date(self) -> DateType:
        if self._clock:
            return self._clock.current_date
        if self._context:
            return self._context.current_date
        return DateType.today()

    def get_current_prices(self) -> dict[str, float]:
        """Get close prices for all universe symbols on current date.

        Uses batch method when available for efficiency.
        Note: this still fetches prices for the FULL universe.
        For targeted lookups, use _data_source.get_close_prices_batch() directly.
        """
        date = self.get_current_date()
        if self._data_source is None:
            return {}
        universe = self.get_universe()
        return self._data_source.get_close_prices_batch(universe, date)

    def get_portfolio_value(self) -> float:
        if not self._portfolio:
            return self._config.initial_cash if self._config else 0.0
        # Strategies run after today's bar is available and should size orders
        # from today's marks, including fills already applied at the open.  The
        # stored state snapshot is intentionally written once at EOD, so using
        # it here would leave sizing one session behind.
        if self._data_source is not None and self._context and self._context.current_date:
            positions = self._portfolio.positions()
            prices = self._data_source.get_close_prices_batch(
                list(positions), self._context.current_date
            )
            market_value = sum(
                position.market_value(prices.get(symbol)) for symbol, position in positions.items()
            )
            return self._portfolio.cash + market_value
        if self._portfolio._state_history:
            return self._portfolio._state_history[-1].total_value
        return self._portfolio.cash

    def get_cash(self) -> float:
        if self._portfolio:
            return self._portfolio.cash
        return 0.0
