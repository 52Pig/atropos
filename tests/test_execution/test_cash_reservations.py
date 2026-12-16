from datetime import date

from execution.broker import SimulatedBroker
from execution.order import OrderSide
from portfolio.state import PortfolioTracker


class FixedPriceSource:
    def get_close_price(self, symbol, day):
        del symbol, day
        return 100.0


def test_pending_buy_reservations_update_incrementally_and_after_order_changes():
    broker = SimulatedBroker(max_pending_sessions=1)
    broker.set_portfolio(PortfolioTracker(25_000.0))
    broker.set_data_source(FixedPriceSource())
    first = broker.order_manager.submit("000001", OrderSide.BUY, 100, timestamp=date(2024, 1, 2))
    second = broker.order_manager.submit("000002", OrderSide.BUY, 100, timestamp=date(2024, 1, 2))
    third = broker.order_manager.submit("000003", OrderSide.BUY, 100, timestamp=date(2024, 1, 2))

    assert broker.receive_order(first) is None
    reservation_after_first = broker._reserved_pending_buy_cash
    assert reservation_after_first > 0
    assert broker.receive_order(second) is None
    assert broker._reserved_pending_buy_cash == reservation_after_first * 2
    assert broker.receive_order(third) is not None
    assert len(broker.pending_orders) == 2

    broker.process_pending_orders(date(2024, 1, 3), {})

    assert not broker.pending_orders
    assert broker._reserved_pending_buy_cash == 0.0
