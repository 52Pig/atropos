"""Tests for the A-share cost model."""

from execution.cost import AShareCostModel, FixedSlippage
from execution.order import OrderSide


class TestAShareCostModel:
    def setup_method(self):
        self.model = AShareCostModel(
            stamp_tax_rate=0.0005,
            commission_rate=0.00025,
            min_commission=5.0,
            transfer_fee_rate=0.00001,
        )

    def test_buy_cost(self):
        cost = self.model.calculate(OrderSide.BUY, price=10.0, quantity=1000)
        trade_value = 10.0 * 1000  # 10,000
        expected_commission = max(trade_value * 0.00025, 5.0)
        assert cost.commission == expected_commission
        assert cost.stamp_tax == 0.0  # no stamp tax on buys
        assert cost.transfer_fee == trade_value * 0.00001
        assert cost.total == cost.commission + cost.stamp_tax + cost.transfer_fee

    def test_sell_cost(self):
        cost = self.model.calculate(OrderSide.SELL, price=10.0, quantity=1000)
        trade_value = 10.0 * 1000
        assert cost.stamp_tax == trade_value * 0.0005  # stamp tax on sells
        assert cost.commission > 0

    def test_min_commission(self):
        cost = self.model.calculate(OrderSide.BUY, price=10.0, quantity=10)
        assert cost.commission == 5.0  # min commission


class TestSlippageModels:
    def test_fixed_slippage_buy(self):
        model = FixedSlippage(bps=1.0)
        adj = model.apply_slippage(OrderSide.BUY, price=10.0, quantity=1000, daily_volume=1000000)
        assert adj > 10.0  # buy slippage increases price

    def test_fixed_slippage_sell(self):
        model = FixedSlippage(bps=1.0)
        adj = model.apply_slippage(OrderSide.SELL, price=10.0, quantity=1000, daily_volume=1000000)
        assert adj < 10.0  # sell slippage decreases price
