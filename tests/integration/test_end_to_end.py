"""End-to-end integration test: full backtest on mock data."""

import pytest
from datetime import date, timedelta

from market_data.csv_source import CsvDataSource
from portfolio.state import PortfolioTracker
from execution.broker import SimulatedBroker
from execution.fill import NextBarOpenFill
from engine.loop import BacktestEngine
from engine.strategy import Strategy


class SimpleMomentumStrategy(Strategy):
    """Buy top 3 stocks by 5-day momentum at each rebalance."""

    def on_init(self):
        self.lookback = 5

    def on_bar(self, timestamp):
        universe = self.get_universe()
        if not universe:
            return

        # Compute 5-day momentum
        momentum = {}
        for sym in universe:
            bars = self._data_source.get_bars(
                [sym], timestamp - timedelta(days=self.lookback * 2), timestamp
            ).get(sym, [])
            if len(bars) >= self.lookback and bars[-1].close > 0 and bars[-self.lookback].close > 0:
                momentum[sym] = bars[-1].close / bars[-self.lookback].close - 1

        # Pick top 3
        ranked = sorted(momentum, key=momentum.get, reverse=True)[:3]

        # Equal weight
        target_weight = 1.0 / len(ranked) if ranked else 0.0
        total_value = self.get_portfolio_value()

        # Current positions
        current_positions = self.get_positions()
        prices = self.get_current_prices()

        # Sell positions not in top 3
        for sym, pos in current_positions.items():
            if sym not in ranked and pos.settled_quantity > 0:
                self.sell(sym, pos.settled_quantity)

        # Buy top 3
        for sym in ranked:
            price = prices.get(sym, 0)
            if price <= 0:
                continue
            current_pos = current_positions.get(sym)
            current_qty = current_pos.quantity if current_pos else 0
            target_value = target_weight * total_value
            target_qty = int(target_value / price)
            target_qty = (target_qty // 100) * 100

            delta = target_qty - current_qty
            if delta > 0:
                self.buy(sym, delta)
            elif delta < 0 and current_pos and current_pos.settled_quantity >= abs(delta):
                self.sell(sym, abs(delta))


class TestEndToEnd:
    def test_full_backtest_with_mock_data(self, temp_data_dir, basic_config):
        """Run a full backtest on 10-symbol mock data for a quarter."""
        config = basic_config
        config.start_date = date(2023, 1, 3)
        config.end_date = date(2023, 3, 31)

        # Build engine
        data_source = CsvDataSource(temp_data_dir)
        portfolio = PortfolioTracker(config.initial_cash)
        broker = SimulatedBroker(
            fill_model=NextBarOpenFill(),
            lot_size=100,
            t1_settlement=True,
        )
        strategy = SimpleMomentumStrategy(name="momentum_test")

        engine = BacktestEngine(config)
        engine.set_data_source(data_source)
        engine.set_portfolio(portfolio)
        engine.set_broker(broker)
        engine.set_strategy(strategy)

        # Run
        context = engine.run()

        # Verify
        results = engine.get_results()
        nav = results["nav_series"]
        assert len(nav) > 0, "NAV series should not be empty"
        assert len({d for d, _ in nav}) == len(nav), "NAV must be recorded once per session"

        nav_values = [v for _, v in nav]
        assert nav_values[0] == config.initial_cash

        stop_reason = context.stop_reason
        assert (
            "drawdown" in stop_reason.lower()
            or "end" in stop_reason.lower()
            or "range" in stop_reason.lower()
        )

        # A completed engine must not be reused: doing so would duplicate
        # event handlers and mutate the same portfolio a second time.
        with pytest.raises(RuntimeError, match="single-run"):
            engine.run()
        assert context.run_metadata["config_sha256"]

    def test_config_validation(self, basic_config):
        config = basic_config
        errors = config.validate()
        assert len(errors) == 0

    def test_data_loading(self, temp_data_dir, basic_config):
        data_source = CsvDataSource(temp_data_dir)
        symbols = data_source.available_symbols()
        assert len(symbols) == 10

        bars_dict = data_source.get_bars(symbols[:3], date(2023, 1, 3), date(2023, 1, 13))
        assert len(bars_dict) > 0

    def test_t1_settlement(self, temp_data_dir, basic_config):
        """Verify T+1: shares bought today cannot be sold today."""
        portfolio = PortfolioTracker(1_000_000.0)
        broker = SimulatedBroker(lot_size=100, t1_settlement=True)
        broker.set_portfolio(portfolio)

        from execution.order import Order, OrderType, OrderSide

        # Buy some shares
        order = Order(
            order_id="test1",
            symbol="000001",
            side=OrderSide.BUY,
            quantity=1000,
            order_type=OrderType.MARKET,
            timestamp=date(2023, 1, 3),
        )
        broker.receive_order(order)

        # Now try to sell the same day — should be rejected (T+1)
        sell_order = Order(
            order_id="test2",
            symbol="000001",
            side=OrderSide.SELL,
            quantity=1000,
            order_type=OrderType.MARKET,
            timestamp=date(2023, 1, 3),
        )
        reason = broker.receive_order(sell_order)
        # Should be rejected because settled_quantity is 0
        assert reason is not None or sell_order.status.name == "REJECTED"
