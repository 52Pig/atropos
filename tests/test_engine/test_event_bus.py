"""Tests for the EventBus."""

from datetime import date

from engine.event import EventType, EventBus


class TestEventBus:
    def test_push_and_pop(self):
        bus = EventBus()
        bus.push_new(EventType.MARKET_DATA, date(2023, 1, 3), {"close": 10.0})
        bus.push_new(EventType.SIGNAL, date(2023, 1, 3), {"alpha": 0.5})

        assert len(bus) == 2
        first = bus.pop()
        assert first.type == EventType.MARKET_DATA
        second = bus.pop()
        assert second.type == EventType.SIGNAL
        assert len(bus) == 0

    def test_ordering_by_timestamp(self):
        bus = EventBus()
        bus.push_new(EventType.MARKET_DATA, date(2023, 1, 5))
        bus.push_new(EventType.MARKET_DATA, date(2023, 1, 3))
        bus.push_new(EventType.MARKET_DATA, date(2023, 1, 4))

        dates = [bus.pop().timestamp for _ in range(3)]
        assert dates == [date(2023, 1, 3), date(2023, 1, 4), date(2023, 1, 5)]

    def test_dispatch(self):
        bus = EventBus()
        received = []

        def handler(event):
            received.append(event.type)

        bus.register(handler, [EventType.FILL, EventType.STOP])
        bus.push_new(EventType.FILL, date(2023, 1, 3))
        bus.push_new(EventType.STOP, date(2023, 1, 3))
        bus.push_new(EventType.SIGNAL, date(2023, 1, 3))

        bus.dispatch_all_for(date(2023, 1, 3))
        assert received == [EventType.FILL, EventType.STOP]  # SIGNAL not registered

    def test_dispatch_all_for_timestamp(self):
        bus = EventBus()
        bus.push_new(EventType.MARKET_DATA, date(2023, 1, 3))
        bus.push_new(EventType.MARKET_DATA, date(2023, 1, 5))

        count = bus.dispatch_all_for(date(2023, 1, 3))
        assert count == 1
        assert len(bus) == 1  # second event remains
