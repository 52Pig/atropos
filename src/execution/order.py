"""Order types, status tracking, and order management."""

from dataclasses import dataclass
from datetime import date as DateType, datetime, time
from enum import Enum, auto
from typing import Optional


class OrderType(Enum):
    MARKET = auto()  # fill at next available price
    LIMIT = auto()  # fill only at or better than limit_price


class OrderSide(Enum):
    BUY = auto()
    SELL = auto()


class OrderStatus(Enum):
    PENDING = auto()
    PARTIALLY_FILLED = auto()
    FILLED = auto()
    CANCELLED = auto()
    REJECTED = auto()


@dataclass
class Order:
    """An order submitted to the simulated broker."""

    order_id: str
    symbol: str
    side: OrderSide
    quantity: int  # target quantity in shares
    order_type: OrderType = OrderType.MARKET
    limit_price: Optional[float] = None
    timestamp: Optional[DateType] = None
    strategy_name: str = ""
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: int = 0
    avg_fill_price: float = 0.0
    commission: float = 0.0
    stamp_tax: float = 0.0
    transfer_fee: float = 0.0
    cancel_reason: str = ""
    reject_reason: str = ""
    pending_sessions: int = 0
    last_attempt_date: Optional[DateType] = None
    # Explicit timing contract.  ``timestamp`` remains the backwards
    # compatible submit-date alias used by older callers.
    signal_timestamp: Optional[datetime] = None
    submit_timestamp: Optional[datetime] = None
    earliest_fill_date: Optional[DateType] = None
    earliest_fill_timestamp: Optional[datetime] = None
    prediction_timestamp: Optional[datetime] = None
    feature_cutoff_timestamp: Optional[datetime] = None
    prediction_date: Optional[DateType] = None
    feature_cutoff_date: Optional[DateType] = None
    # Canonical identifiers shared with live adapters.  ``order_id`` remains
    # the historical internal identifier; ``client_order_id`` is stable across
    # retries/restarts and ``broker_order_id`` is populated by a live broker.
    client_order_id: Optional[str] = None
    broker_order_id: Optional[str] = None
    execution_timestamp: Optional[datetime] = None

    def __post_init__(self) -> None:
        # Normalize date/datetime aliases at the boundary.  Direct callers
        # often construct ``Order`` instead of going through OrderManager;
        # allowing a ``date`` in a datetime field silently corrupts the timing
        # audit after serialization and restart.
        if type(self.timestamp) is datetime:
            self.timestamp = self.timestamp.date()
        for name in (
            "signal_timestamp",
            "submit_timestamp",
            "earliest_fill_timestamp",
            "prediction_timestamp",
            "feature_cutoff_timestamp",
        ):
            value = getattr(self, name)
            if type(value) is DateType:
                setattr(self, name, datetime.combine(value, time(0, 0)))
        if self.timestamp is None and self.submit_timestamp is not None:
            self.timestamp = self.submit_timestamp.date()
        if not self.client_order_id:
            self.client_order_id = self.order_id

        if (
            self.signal_timestamp is not None
            and self.submit_timestamp is not None
            and self.submit_timestamp < self.signal_timestamp
        ):
            raise ValueError("submit_timestamp cannot precede signal_timestamp")
        if (
            self.feature_cutoff_timestamp is not None
            and self.prediction_timestamp is not None
            and self.prediction_timestamp < self.feature_cutoff_timestamp
        ):
            raise ValueError("prediction_timestamp cannot precede feature_cutoff_timestamp")
        if (
            self.prediction_timestamp is not None
            and self.earliest_fill_timestamp is not None
            and self.earliest_fill_timestamp < self.prediction_timestamp
        ):
            raise ValueError("earliest_fill_timestamp cannot precede prediction_timestamp")

    @property
    def remaining_quantity(self) -> int:
        return self.quantity - self.filled_quantity

    @property
    def is_buy(self) -> bool:
        return self.side == OrderSide.BUY

    @property
    def is_sell(self) -> bool:
        return self.side == OrderSide.SELL

    @property
    def is_open(self) -> bool:
        return self.status in (OrderStatus.PENDING, OrderStatus.PARTIALLY_FILLED)

    @property
    def total_cost(self) -> float:
        return self.commission + self.stamp_tax + self.transfer_fee

    def fill(
        self, quantity: int, price: float, execution_timestamp: Optional[datetime] = None
    ) -> None:
        """Record a partial or full fill."""
        if not self.is_open:
            raise ValueError(f"Cannot fill order {self.order_id} in status {self.status.name}")
        if quantity <= 0:
            raise ValueError("fill quantity must be positive")
        if quantity > self.remaining_quantity:
            raise ValueError(
                f"fill quantity {quantity} exceeds remaining quantity {self.remaining_quantity}"
            )
        prev_total = self.avg_fill_price * self.filled_quantity
        self.filled_quantity += quantity
        new_total = prev_total + price * quantity
        self.avg_fill_price = new_total / self.filled_quantity if self.filled_quantity > 0 else 0.0
        if self.filled_quantity >= self.quantity:
            self.status = OrderStatus.FILLED
        else:
            self.status = OrderStatus.PARTIALLY_FILLED
        if execution_timestamp is not None:
            self.execution_timestamp = execution_timestamp

    def to_dict(self) -> dict:
        """Serialize the complete order lifecycle for restart/reconciliation."""
        result = {}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, (OrderSide, OrderType, OrderStatus)):
                value = value.name
            elif isinstance(value, DateType):
                value = value.isoformat()
            result[name] = value
        return result

    @classmethod
    def from_dict(cls, data: dict) -> "Order":
        values = dict(data)
        for name, enum_type in (
            ("side", OrderSide),
            ("order_type", OrderType),
            ("status", OrderStatus),
        ):
            if isinstance(values.get(name), str):
                values[name] = enum_type[values[name]]
        for name in (
            "timestamp",
            "last_attempt_date",
            "earliest_fill_date",
            "prediction_date",
            "feature_cutoff_date",
        ):
            value = values.get(name)
            if isinstance(value, str):
                values[name] = DateType.fromisoformat(value)
        for name in (
            "signal_timestamp",
            "submit_timestamp",
            "earliest_fill_timestamp",
            "prediction_timestamp",
            "feature_cutoff_timestamp",
            "execution_timestamp",
        ):
            value = values.get(name)
            if isinstance(value, str):
                values[name] = datetime.fromisoformat(value)
        allowed = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in values.items() if k in allowed})


class OrderManager:
    """Tracks all orders across their lifecycle."""

    def __init__(self):
        self._orders: dict[str, Order] = {}
        self._client_order_index: dict[str, str] = {}
        self._counter: int = 0

    def _next_id(self) -> str:
        self._counter += 1
        return f"ORD{self._counter:08d}"

    def submit(
        self,
        symbol: str,
        side: OrderSide,
        quantity: int,
        order_type: OrderType = OrderType.MARKET,
        limit_price: Optional[float] = None,
        timestamp: Optional[DateType] = None,
        strategy_name: str = "",
        signal_timestamp: Optional[datetime] = None,
        submit_timestamp: Optional[datetime] = None,
        earliest_fill_date: Optional[DateType] = None,
        earliest_fill_timestamp: Optional[datetime] = None,
        prediction_timestamp: Optional[datetime] = None,
        feature_cutoff_timestamp: Optional[datetime] = None,
        prediction_date: Optional[DateType] = None,
        feature_cutoff_date: Optional[DateType] = None,
        client_order_id: Optional[str] = None,
        broker_order_id: Optional[str] = None,
    ) -> Order:
        if client_order_id:
            existing = self.find_by_client_order_id(client_order_id)
            if existing is not None:
                same_intent = (
                    existing.symbol == symbol
                    and existing.side == side
                    and existing.quantity == quantity
                    and existing.order_type == order_type
                    and existing.limit_price == limit_price
                )
                if not same_intent:
                    raise ValueError(
                        f"client_order_id collision with different order intent: {client_order_id}"
                    )
                return existing
        order = Order(
            order_id=self._next_id(),
            symbol=symbol,
            side=side,
            quantity=quantity,
            order_type=order_type,
            limit_price=limit_price,
            timestamp=timestamp,
            strategy_name=strategy_name,
            signal_timestamp=signal_timestamp,
            submit_timestamp=submit_timestamp or timestamp,
            earliest_fill_date=earliest_fill_date,
            earliest_fill_timestamp=earliest_fill_timestamp,
            prediction_timestamp=prediction_timestamp,
            feature_cutoff_timestamp=feature_cutoff_timestamp,
            prediction_date=prediction_date,
            feature_cutoff_date=feature_cutoff_date,
            client_order_id=client_order_id,
            broker_order_id=broker_order_id,
        )
        self._orders[order.order_id] = order
        if order.client_order_id:
            self._client_order_index[order.client_order_id] = order.order_id
        return order

    def cancel(self, order_id: str, reason: str = "") -> Optional[Order]:
        order = self._orders.get(order_id)
        if order and order.is_open:
            order.status = OrderStatus.CANCELLED
            order.cancel_reason = reason
            return order
        return None

    def reject(self, order_id: str, reason: str = "") -> Optional[Order]:
        order = self._orders.get(order_id)
        if order:
            order.status = OrderStatus.REJECTED
            order.reject_reason = reason
            return order
        return None

    def get(self, order_id: str) -> Optional[Order]:
        return self._orders.get(order_id)

    def find_by_client_order_id(self, client_order_id: str) -> Optional[Order]:
        """Find an order by the stable id used for idempotent broker retries."""
        if not client_order_id:
            return None
        order_id = self._client_order_index.get(client_order_id)
        if order_id is not None:
            return self._orders.get(order_id)
        return None

    def register(self, order: Order) -> Order:
        """Register an externally constructed order without changing its id."""
        existing = self._orders.get(order.order_id)
        if existing is not None and existing is not order:
            raise ValueError(f"order_id already registered: {order.order_id}")
        self._orders[order.order_id] = order
        if order.client_order_id:
            self._client_order_index[order.client_order_id] = order.order_id
        # Orders can be restored or supplied by a live adapter with an
        # externally allocated ORD######## identifier.  Advance the local
        # sequence so the next generated id cannot collide with it.
        if order.order_id.startswith("ORD"):
            suffix = order.order_id[3:]
            if suffix.isdigit():
                self._counter = max(self._counter, int(suffix))
        return order

    def get_open_orders(self, symbol: Optional[str] = None) -> list[Order]:
        result = [o for o in self._orders.values() if o.is_open]
        if symbol:
            result = [o for o in result if o.symbol == symbol]
        return result

    def get_filled_orders(self) -> list[Order]:
        return [o for o in self._orders.values() if o.status == OrderStatus.FILLED]

    def all_orders(self) -> list[Order]:
        return list(self._orders.values())

    def snapshot(self) -> dict:
        return {"counter": self._counter, "orders": [o.to_dict() for o in self._orders.values()]}

    def restore(self, snapshot: dict) -> None:
        self._counter = int(snapshot.get("counter", 0))
        self._orders = {}
        self._client_order_index = {}
        for data in snapshot.get("orders", []):
            order = Order.from_dict(data)
            self._orders[order.order_id] = order
            if order.client_order_id:
                self._client_order_index[order.client_order_id] = order.order_id
