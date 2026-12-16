from datetime import date

from market_data.schema import Bar
from execution.broker import SimulatedBroker
from execution.fill import Fill, FillModel
from execution.order import Order, OrderSide
from portfolio.state import PortfolioTracker


class _DeterministicRawFill(FillModel):
    def __init__(self, price):
        self.price = price

    def simulate_fill(self, order, bar_data, prev_close=None):
        quantity = min(order.remaining_quantity, 100)
        if quantity <= 0:
            return None
        bar = bar_data.get(order.symbol)
        return Fill(
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            quantity=quantity,
            price=self.price,
            commission=0,
            stamp_tax=0,
            transfer_fee=0,
            timestamp=bar.date,
            remaining_quantity=order.remaining_quantity - quantity,
            client_order_id=order.client_order_id,
        )


def test_broker_partial_fill_then_t1_sellable_next_session():
    portfolio = PortfolioTracker(100_000)
    broker = SimulatedBroker(
        fill_model=_DeterministicRawFill(10), max_participation_rate=1, max_pending_sessions=3
    )
    broker.set_portfolio(portfolio)
    order = Order("buy-1", "600000.SH", OrderSide.BUY, 200, timestamp=date(2026, 1, 5))
    assert broker.receive_order(order) is None
    day1 = broker.process_pending_orders(
        date(2026, 1, 5),
        {"600000.SH": Bar("600000.SH", date(2026, 1, 5), 10, 10, 10, 10, 1000, 10000)},
    )
    assert len(day1) == 1 and day1[0].quantity == 100
    assert portfolio.apply_fill(day1[0])
    assert portfolio.get_position("600000.SH").settled_quantity == 0
    sell = Order("same-day-sell", "600000.SH", OrderSide.SELL, 100, timestamp=date(2026, 1, 5))
    assert "sellable shares" in broker.receive_order(sell)

    broker.settle(date(2026, 1, 5))
    day2 = broker.process_pending_orders(
        date(2026, 1, 6),
        {"600000.SH": Bar("600000.SH", date(2026, 1, 6), 10.2, 10.2, 10.2, 10.2, 1000, 10200)},
    )
    assert len(day2) == 1 and day2[0].quantity == 100
    assert portfolio.apply_fill(day2[0])
    assert order.filled_quantity == 200
    broker.settle(date(2026, 1, 6))
    assert portfolio.get_position("600000.SH").settled_quantity == 200


def test_selling_settled_lot_does_not_make_same_day_buy_sellable():
    position = PortfolioTracker(100_000).get_or_create_position("600000.SH")
    position.quantity = 200
    position.settled_quantity = 100

    position.update_sell(100, 10.3)
    position.update_buy(100, 10.2)

    assert position.quantity == 200
    assert position.settled_quantity == 0
