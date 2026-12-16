"""Simulated broker for A-share trading.

Encodes critical A-share market microstructure rules:
1. T+1 settlement: shares bought today cannot be sold today
2. Lot size: 100-share rounding
3. Price limits: orders outside limit band are rejected
4. Cash availability checks
5. Short-selling restricted list (融券标的)
"""

from collections import defaultdict
import copy
from dataclasses import replace
from datetime import date as DateType
import math
from typing import Optional

from .order import Order, OrderSide, OrderStatus, OrderManager
from engine.event import EventType
from .fill import Fill, FillModel, NextBarOpenFill
from .cost import AShareCostModel


class SimulatedBroker:
    """Central execution coordinator.

    Receives ORDER_SUBMIT events, validates them against market rules,
    holds pending orders, simulates fills on the next bar, and emits FILL events.
    """

    LOT_SIZE = 100

    def __init__(
        self,
        fill_model: Optional[FillModel] = None,
        cost_model: Optional[AShareCostModel] = None,
        lot_size: int = 100,
        t1_settlement: bool = True,
        shortable_symbols: Optional[set[str]] = None,
        max_participation_rate: float = 0.05,
        max_pending_sessions: int = 1,
    ):
        self.fill_model = fill_model or NextBarOpenFill()
        self.cost_model = cost_model or AShareCostModel()
        self.lot_size = lot_size
        self.t1_settlement = t1_settlement
        self.shortable_symbols = shortable_symbols or set()
        if not 0 < max_participation_rate <= 1:
            raise ValueError("max_participation_rate must be in (0, 1]")
        if max_pending_sessions < 1:
            raise ValueError("max_pending_sessions must be at least 1")
        self.max_participation_rate = max_participation_rate
        self.max_pending_sessions = max_pending_sessions

        self.order_manager = OrderManager()
        self.pending_orders: list[Order] = []
        self._reserved_pending_buy_cash = 0.0

        # Per-symbol: shares bought today that haven't settled yet
        self._unsettled_buys: dict[str, int] = defaultdict(int)

        # Per-symbol: previous bar's close, used to evaluate price-limit bands
        self._last_close: dict[str, float] = {}

        # Event bus reference (injected by engine)
        self._bus = None
        # Portfolio tracker reference (injected by engine)
        self._portfolio = None
        # Data source reference
        self._data_source = None

    def set_bus(self, bus) -> None:
        self._bus = bus

    def set_portfolio(self, portfolio) -> None:
        self._portfolio = portfolio

    def set_data_source(self, data_source) -> None:
        self._data_source = data_source

    def receive_order(self, order: Order) -> Optional[str]:
        """Validate and enqueue an order. Returns reject reason or None if accepted."""
        existing = self.order_manager.find_by_client_order_id(order.client_order_id or "")
        if existing is order and order in self.pending_orders:
            return None
        if existing is order and order.status != OrderStatus.PENDING:
            return None
        if existing is not None and existing is not order:
            # A retry after a timeout must not create a second live order.  The
            # existing lifecycle remains the source of truth for reconciliation.
            return existing.reject_reason if existing.status == OrderStatus.REJECTED else None
        self.order_manager.register(order)
        reason = self._validate(order)
        if reason:
            order.status = OrderStatus.REJECTED
            order.reject_reason = reason
            if self._bus is not None:
                self._bus.push_new(EventType.ORDER_REJECTED, order.timestamp, (order, reason))
            return reason

        self.pending_orders.append(order)
        self._reserved_pending_buy_cash += self._pending_buy_reservation(order)
        return None

    def _pending_buy_reservation(self, pending: Order) -> float:
        if pending.side != OrderSide.BUY or not pending.is_open:
            return 0.0
        pending_price = pending.limit_price
        if (
            pending_price is None
            and self._data_source is not None
            and pending.timestamp is not None
        ):
            pending_price = self._data_source.get_close_price(pending.symbol, pending.timestamp)
        if pending_price is None or pending_price <= 0:
            return 0.0
        pending_safe_price = pending_price * 1.05
        pending_value = pending_safe_price * pending.remaining_quantity
        pending_cost = self.cost_model.calculate(
            OrderSide.BUY, pending_safe_price, pending.remaining_quantity
        )
        cumulative_notional = pending.avg_fill_price * pending.filled_quantity
        final_commission = max(
            (cumulative_notional + pending_value) * self.cost_model.commission_rate,
            self.cost_model.min_commission,
        )
        incremental_commission = max(0.0, final_commission - pending.commission)
        return (
            pending_value
            + incremental_commission
            + pending_cost.stamp_tax
            + pending_cost.transfer_fee
        )

    def _refresh_pending_buy_reservation(self) -> None:
        self._reserved_pending_buy_cash = sum(
            self._pending_buy_reservation(order) for order in self.pending_orders
        )

    def _validate(self, order: Order) -> Optional[str]:
        """Check all A-share trading rules. Returns reject reason or None."""
        # Lot size
        if order.quantity % self.lot_size != 0:
            return f"Quantity {order.quantity} not multiple of lot size {self.lot_size}"

        if order.quantity <= 0:
            return f"Quantity {order.quantity} must be positive"

        # Cash check for buys, including cash already committed to other open
        # buy orders.  Checking each order against the same free-cash balance
        # lets a multi-order rebalance overbook the account.
        if order.side == OrderSide.BUY and self._portfolio is not None:
            if order.limit_price is not None:
                price = order.limit_price
            elif self._data_source is not None and order.timestamp is not None:
                # Estimate using last known close price
                price = self._data_source.get_close_price(order.symbol, order.timestamp)
                if price is None or price <= 0:
                    price = None
            else:
                price = None

            if price is not None:
                # Add 5% safety margin for next-day price movement
                safe_price = price * 1.05
                est_value = safe_price * order.quantity
                est_cost = self.cost_model.calculate(OrderSide.BUY, safe_price, order.quantity)
                total_needed = est_value + est_cost.total
                reserved = self._reserved_pending_buy_cash
                available = self._portfolio.cash - reserved
                if available < total_needed:
                    return (
                        f"Insufficient uncommitted cash: need {total_needed:.2f}, "
                        f"available {max(0.0, available):.2f} "
                        f"(cash={self._portfolio.cash:.2f}, reserved={reserved:.2f})"
                    )

        # Reserve settled inventory across open sell orders.  The reservation
        # applies with or without T+1; otherwise two orders can each pass the
        # check and sell the same shares.
        if order.side == OrderSide.SELL and self._portfolio is not None:
            pos = self._portfolio.get_position(order.symbol)
            reserved = sum(
                o.remaining_quantity
                for o in self.pending_orders
                if o.symbol == order.symbol and o.side == OrderSide.SELL and o.is_open
            )
            sellable = (pos.settled_quantity if self.t1_settlement else pos.quantity) if pos else 0
            available = sellable - reserved
            if available < order.quantity:
                settled = sellable
                return (
                    f"Sell quantity {order.quantity} exceeds available sellable shares "
                    f"{max(0, available)} (settled={settled}, reserved={reserved})"
                )

        # Short-selling check
        if order.side == OrderSide.SELL and self._portfolio is not None:
            pos = self._portfolio.get_position(order.symbol)
            if (pos is None or pos.quantity == 0) and order.symbol not in self.shortable_symbols:
                return f"Short selling not allowed for {order.symbol}"

        return None

    def _max_fill_quantity(self, order: Order, bar, already_filled: int = 0) -> int:
        volume = int(getattr(bar, "volume", 0) or 0)
        if volume <= 0:
            return 0
        capacity = int(math.floor(volume * self.max_participation_rate)) - already_filled
        capacity = (capacity // self.lot_size) * self.lot_size
        return min(order.remaining_quantity, capacity)

    def _simulate_fill(self, order: Order, bar_data: dict, prev_close, quantity: int):
        if quantity <= 0:
            return None
        # Existing fill models read order.remaining_quantity.  Use a copy to
        # cap this attempt without mutating the real order before acceptance.
        effective = copy.copy(order)
        effective.quantity = order.filled_quantity + quantity
        if self._data_source is not None and hasattr(self._data_source, "get_is_st"):
            bar = bar_data.get(order.symbol)
            effective.is_st = self._data_source.get_is_st(order.symbol, bar.date) if bar else False
        return self.fill_model.simulate_fill(effective, bar_data, prev_close)

    def process_pending_orders(self, timestamp: DateType, bar_data: dict) -> list[Fill]:
        """Attempt to fill all pending orders against current bar data.

        Called by the engine at the start of each bar period.
        Fills pending orders from the PREVIOUS day using the CURRENT bar's prices.
        """
        fills = []
        # Track cumulative cash usage within this batch to avoid over-spending
        pending_cash_delta: float = 0.0
        sell_filled: dict[str, int] = defaultdict(int)
        volume_filled: dict[str, int] = defaultdict(int)

        for order in list(self.pending_orders):
            if not order.is_open:
                continue
            if order.earliest_fill_date is not None and timestamp < order.earliest_fill_date:
                # The order exists for audit/reconciliation, but cannot be
                # attempted before the strategy's declared execution window.
                continue
            if order.last_attempt_date != timestamp:
                order.pending_sessions += 1
                order.last_attempt_date = timestamp

            # Check if symbol is suspended today
            bar = bar_data.get(order.symbol)
            if bar is None:
                if order.pending_sessions >= self.max_pending_sessions:
                    self._cancel_order(order, "expired: no market bar")
                continue  # no fill on suspension days

            prev_close = self._last_close.get(order.symbol)
            quantity = self._max_fill_quantity(order, bar, volume_filled[order.symbol])
            if order.side == OrderSide.SELL and self._portfolio is not None:
                pos = self._portfolio.get_position(order.symbol)
                settled = pos.settled_quantity if pos else 0
                quantity = min(quantity, max(0, settled - sell_filled[order.symbol]))
                quantity = (quantity // self.lot_size) * self.lot_size
            fill = self._simulate_fill(order, bar_data, prev_close, quantity)
            if fill is not None:
                # Correct commission with order lifecycle state; partial fills share one minimum.
                cumulative_notional = order.avg_fill_price * order.filled_quantity
                final_commission = max(
                    (cumulative_notional + fill.price * fill.quantity)
                    * self.cost_model.commission_rate,
                    self.cost_model.min_commission,
                )
                fill = replace(fill, commission=max(0.0, final_commission - order.commission))
            if fill is not None:
                # Fill-time cash check: track cumulative cash usage across fills
                if self._portfolio is not None:
                    if order.side == OrderSide.BUY:
                        trade_value = fill.price * fill.quantity
                        total_needed = (
                            trade_value + fill.commission + fill.stamp_tax + fill.transfer_fee
                        )
                        available = self._portfolio.cash - pending_cash_delta
                        if total_needed > available:
                            fill = None
                        else:
                            pending_cash_delta += total_needed
                    else:
                        # Sell: cash will increase
                        trade_value = fill.price * fill.quantity
                        pending_cash_delta -= (
                            trade_value - fill.commission - fill.stamp_tax - fill.transfer_fee
                        )
                        sell_filled[order.symbol] += fill.quantity

            if fill is not None:
                # A deterministic execution id makes fill events safe to
                # replay during restart/reconciliation.  The pre-fill count
                # distinguishes legitimate partial fills of one order.
                if fill.fill_id is None:
                    fill = replace(
                        fill,
                        fill_id=(
                            f"{order.client_order_id or order.order_id}:"
                            f"{timestamp.isoformat()}:{order.filled_quantity}:"
                            f"{fill.quantity}:{fill.price:.10f}"
                        ),
                    )
                volume_filled[order.symbol] += fill.quantity
                # Update order
                order.fill(fill.quantity, fill.price, fill.execution_timestamp)
                order.commission += fill.commission
                order.stamp_tax += fill.stamp_tax
                order.transfer_fee += fill.transfer_fee

                # Track unsettled buys for T+1
                if order.side == OrderSide.BUY:
                    self._unsettled_buys[order.symbol] += fill.quantity

                fills.append(fill)

                # Emit fill event
                if self._bus is not None:
                    self._bus.push_new(EventType.FILL, timestamp, fill)

            if order.is_open and order.pending_sessions >= self.max_pending_sessions:
                self._cancel_order(order, "expired: pending session limit")

        # Remove filled/cancelled orders
        self.pending_orders = [
            o
            for o in self.pending_orders
            if o.status in (OrderStatus.PENDING, OrderStatus.PARTIALLY_FILLED)
        ]
        self._refresh_pending_buy_reservation()

        # Record today's close as tomorrow's prev_close for price-limit checks
        for symbol, bar in bar_data.items():
            self._last_close[symbol] = bar.close

        return fills

    def settle(self, timestamp: DateType) -> None:
        """End-of-day settlement: mark today's buys as settled.

        Called during the SETTLEMENT event at the end of each trading day.
        Shares bought today become sellable tomorrow.
        """
        if self._portfolio is not None:
            for symbol, quantity in self._unsettled_buys.items():
                pos = self._portfolio.get_position(symbol)
                if pos is not None:
                    pos.settled_quantity += quantity

        self._unsettled_buys.clear()

    def cancel_all_orders(self, reason: str = "") -> list[Order]:
        cancelled = []
        for order in self.pending_orders:
            self._cancel_order(order, reason)
            cancelled.append(order)
        self.pending_orders.clear()
        self._reserved_pending_buy_cash = 0.0
        return cancelled

    def cancel_symbol_orders(self, symbol: str, reason: str = "") -> list[Order]:
        """Cancel open orders before an ex-date action is applied."""
        cancelled = []
        for order in list(self.pending_orders):
            if order.symbol == symbol and order.is_open:
                self._cancel_order(order, reason)
                cancelled.append(order)
        self.pending_orders = [o for o in self.pending_orders if o.is_open]
        self._refresh_pending_buy_reservation()
        return cancelled

    def _cancel_order(self, order: Order, reason: str = "") -> None:
        if self.order_manager.cancel(order.order_id, reason) is None and order.is_open:
            order.status = OrderStatus.CANCELLED
            order.cancel_reason = reason

    def snapshot(self) -> dict:
        """Serialize broker state needed to resume pending execution."""
        return {
            "pending_orders": [o.to_dict() for o in self.pending_orders],
            "unsettled_buys": dict(self._unsettled_buys),
            "last_close": dict(self._last_close),
            "order_manager": self.order_manager.snapshot(),
        }

    def reconciliation_snapshot(self) -> dict:
        """Return the broker-side order view for restart reconciliation."""
        # A live broker normally exposes open orders reliably; historical
        # filled/cancelled records are reconciled through fills and positions.
        return {"orders": [order.to_dict() for order in self.order_manager.get_open_orders()]}

    def restore(self, snapshot: dict) -> None:
        """Restore broker state after wiring portfolio and event bus."""
        self.order_manager.restore(snapshot.get("order_manager", {}))
        self.pending_orders = []
        for data in snapshot.get("pending_orders", []):
            order_id = data.get("order_id")
            order = self.order_manager.get(order_id) if order_id else None
            if order is None:
                order = Order.from_dict(data)
                self.order_manager._orders[order.order_id] = order
            self.pending_orders.append(order)
        self._unsettled_buys = defaultdict(
            int,
            {
                str(symbol): int(quantity)
                for symbol, quantity in snapshot.get("unsettled_buys", {}).items()
            },
        )
        self._last_close = {
            str(symbol): float(price) for symbol, price in snapshot.get("last_close", {}).items()
        }
        self._refresh_pending_buy_reservation()

    def cancel_order(self, order_id: str, reason: str = "cancelled by strategy") -> Optional[Order]:
        for order in list(self.pending_orders):
            if order.order_id == order_id:
                self._cancel_order(order, reason)
                self.pending_orders = [o for o in self.pending_orders if o.is_open]
                self._refresh_pending_buy_reservation()
                return order
        return self.order_manager.cancel(order_id, reason)

    def get_unsettled_quantity(self, symbol: str) -> int:
        return self._unsettled_buys.get(symbol, 0)
