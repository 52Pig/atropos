"""Event-driven architecture backtest.

The EventBus is a heapq-backed priority queue ordered by (timestamp_ordinal, sequence_number).
This ensures deterministic event ordering even when multiple events share the same timestamp.
"""

import heapq
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date as DateType
from enum import Enum, auto
from typing import Any, Callable, Optional


class EventType(Enum):
    MARKET_DATA = auto()  # payload: dict[str, Bar] -- latest bars for all symbols
    SIGNAL = auto()  # payload: Signal -- strategy signal (alpha vector)
    ORDER_SUBMIT = auto()  # payload: Order -- order sent to broker
    ORDER_CANCEL = auto()  # payload: str (order_id)
    ORDER_REJECTED = auto()  # payload: (Order, reason_str)
    FILL = auto()  # payload: Fill -- confirmed fill
    PORTFOLIO_UPDATE = auto()  # payload: PortfolioState
    SETTLEMENT = auto()  # payload: date -- end-of-day mark-to-market
    STOP = auto()  # payload: str -- reason


@dataclass(order=True)
class Event:
    """An event in the backtesting event bus.

    Ordered by (timestamp_ordinal, sequence_number) for deterministic dispatch.
    """

    sort_key: tuple = field(compare=True, default_factory=lambda: (0, 0))
    type: EventType = field(compare=False, default=EventType.MARKET_DATA)
    timestamp: DateType = field(compare=False, default_factory=DateType.today)
    payload: Any = field(compare=False, default=None)

    @classmethod
    def create(
        cls,
        event_type: EventType,
        timestamp: DateType,
        payload: Any = None,
        sequence: int = 0,
    ) -> "Event":
        ordinal = timestamp.toordinal()
        return cls(
            sort_key=(ordinal, sequence),
            type=event_type,
            timestamp=timestamp,
            payload=payload,
        )


EventHandler = Callable[[Event], None]


class EventBus:
    """Priority-queue-based event bus for deterministic backtesting.

    Events are dequeued in order of (timestamp, sequence_number). Handlers
    can be registered globally (for all event types) or per event type.
    """

    def __init__(self):
        self._queue: list[Event] = []
        self._sequence: int = 0
        self._handlers: dict[EventType, list[EventHandler]] = defaultdict(list)
        self._global_handlers: list[EventHandler] = []

    def register(self, handler: EventHandler, event_types: list[EventType]) -> None:
        """Register a handler for specific event types."""
        for et in event_types:
            self._handlers[et].append(handler)

    def register_all(self, handler: EventHandler) -> None:
        """Register a handler for all event types."""
        self._global_handlers.append(handler)

    def next_sequence(self) -> int:
        self._sequence += 1
        return self._sequence

    def push(self, event: Event) -> None:
        heapq.heappush(self._queue, event)

    def push_new(
        self,
        event_type: EventType,
        timestamp: DateType,
        payload: Any = None,
    ) -> Event:
        event = Event.create(event_type, timestamp, payload, self.next_sequence())
        heapq.heappush(self._queue, event)
        return event

    def pop(self) -> Optional[Event]:
        if self._queue:
            return heapq.heappop(self._queue)
        return None

    def peek(self) -> Optional[Event]:
        return self._queue[0] if self._queue else None

    def has_events(self) -> bool:
        return len(self._queue) > 0

    def has_events_for(self, timestamp: DateType) -> bool:
        if not self._queue:
            return False
        ordinal = timestamp.toordinal()
        return self._queue[0].sort_key[0] <= ordinal

    def dispatch(self, event: Event) -> None:
        """Dispatch an event to all registered handlers."""
        handlers = self._handlers.get(event.type, [])
        for h in handlers:
            h(event)
        for h in self._global_handlers:
            h(event)

    def dispatch_one(self) -> bool:
        """Pop and dispatch one event. Returns True if an event was dispatched."""
        event = self.pop()
        if event is None:
            return False
        self.dispatch(event)
        return True

    def dispatch_all_for(self, timestamp: DateType) -> int:
        """Dispatch all events for a given timestamp. Returns count dispatched."""
        count = 0
        ordinal = timestamp.toordinal()
        while self._queue and self._queue[0].sort_key[0] <= ordinal:
            event = heapq.heappop(self._queue)
            self.dispatch(event)
            count += 1
        return count

    def clear(self) -> None:
        self._queue.clear()
        self._sequence = 0

    def __len__(self) -> int:
        return len(self._queue)
