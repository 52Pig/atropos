"""Event-engine-backed portfolio tests for factor and model pipeline outputs."""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Mapping, Union

from backtest.application.performance import summary_statistics
from ..application.factory import build_runtime
from ..config import BacktestConfig
from engine.strategy import Strategy
from .storage import write_csv, write_json


class TargetWeightStrategy(Strategy):
    """Rebalance to dated long-only target weights after each daily close."""

    prediction_timing_mode = "after_close"

    def __init__(self, targets: Mapping[date, Mapping[str, float]], name: str):
        super().__init__(name)
        self.targets = {day: dict(weights) for day, weights in targets.items()}
        self.order_intents = {}
        self.fills = []
        self.timing_violations = []

    def _submit(self, order):
        if order is not None:
            self.order_intents[order.order_id] = order.signal_timestamp

    def required_market_symbols(self, timestamp: date) -> list[str]:
        symbols = set(self.targets.get(timestamp, {}))
        symbols.update(position.symbol for position in self.get_positions().values())
        if self._broker is not None:
            symbols.update(order.symbol for order in self._broker.pending_orders if order.is_open)
        return sorted(symbols)

    def on_bar(self, timestamp: date) -> None:
        target_weights = self.targets.get(timestamp, {})
        positions = self.get_positions()
        current_prices = self._data_source.get_close_prices_batch(
            sorted(set(positions) | set(target_weights)), timestamp
        )
        portfolio_value = self.get_portfolio_value()
        lot_size = self._config.lot_size

        desired_quantities = {}
        for symbol, weight in target_weights.items():
            price = current_prices.get(symbol)
            if price is None or price <= 0 or weight <= 0:
                continue
            budget = portfolio_value * min(float(weight), 1.0)
            shares = int(math.floor(budget / price / lot_size)) * lot_size
            if shares:
                desired_quantities[symbol] = shares

        for symbol, position in list(positions.items()):
            desired = desired_quantities.get(symbol, 0)
            quantity_to_sell = min(max(0, position.quantity - desired), position.settled_quantity)
            quantity_to_sell = quantity_to_sell // lot_size * lot_size
            if quantity_to_sell:
                self._submit(self.sell(symbol, quantity_to_sell))

        current_positions = self.get_positions()
        for symbol, desired in desired_quantities.items():
            position = current_positions.get(symbol)
            current_quantity = position.quantity if position else 0
            quantity_to_buy = max(0, desired - current_quantity)
            quantity_to_buy = quantity_to_buy // lot_size * lot_size
            if quantity_to_buy:
                self._submit(self.buy(symbol, quantity_to_buy))

    def on_fill(self, fill) -> None:
        self.fills.append(fill)
        signal_time = self.order_intents.get(fill.order_id)
        if signal_time is None or fill.execution_timestamp is None:
            self.timing_violations.append(
                {"order_id": fill.order_id, "reason": "missing signal or execution timestamp"}
            )
        elif fill.execution_timestamp <= signal_time:
            self.timing_violations.append(
                {"order_id": fill.order_id, "reason": "fill did not follow signal"}
            )


def run_target_backtest(
    config: BacktestConfig,
    data_source,
    targets: Mapping[date, Mapping[str, float]],
    strategy_name: str,
    output_dir: Union[str, Path],
) -> dict:
    """Run one target stream through the shared Atropos broker and engine."""
    config.generate_report = False
    config.generate_plots = False
    config.output_dir = str(output_dir)
    runtime = build_runtime(config, data_source=data_source)
    strategy = TargetWeightStrategy(targets, strategy_name)
    runtime.set_strategy(strategy)
    context = runtime.run()

    dates = [day for day, _ in context.nav_series]
    nav = [float(value) for _, value in context.nav_series]
    returns = list(context.daily_returns)
    if len(dates) != len(targets):
        missing = sorted(set(targets) - set(dates))
        if missing:
            raise ValueError(f"Backtest omitted target sessions: {missing[:5]}")
    if strategy.timing_violations:
        raise ValueError(f"Backtest timing violations: {strategy.timing_violations[:5]}")

    benchmark_symbol = config.benchmark
    benchmark_closes = [data_source.get_close_price(benchmark_symbol, day) for day in dates]
    benchmark_nav = []
    benchmark_returns = []
    missing_benchmark_dates = [
        day.isoformat()
        for day, value in zip(dates, benchmark_closes)
        if value is None or float(value) <= 0
    ]
    benchmark_complete = bool(benchmark_closes) and not missing_benchmark_dates
    if benchmark_complete and all(
        value is not None and float(value) > 0 for value in benchmark_closes
    ):
        base_price = float(benchmark_closes[0])
        benchmark_nav = [float(value) / base_price for value in benchmark_closes]
        benchmark_returns = [0.0] + [
            benchmark_closes[index] / benchmark_closes[index - 1] - 1.0
            for index in range(1, len(benchmark_closes))
        ]
    stats = summary_statistics(
        returns,
        nav,
        runtime.portfolio.get_trade_log(),
        benchmark_returns=benchmark_returns or None,
        initial_value=config.initial_cash,
    )
    curve = [
        {
            "date": day.isoformat(),
            "nav": value / config.initial_cash,
            "drawdown": _drawdown(nav, index, config.initial_cash),
            "daily_return": returns[index] if index < len(returns) else 0.0,
            "benchmark_nav": benchmark_nav[index] if benchmark_nav else None,
        }
        for index, (day, value) in enumerate(zip(dates, nav))
    ]
    fill_rows = [
        {
            "signal_date": strategy.order_intents.get(fill.order_id).date().isoformat(),
            "fill_date": fill.timestamp.isoformat(),
            "execution_timestamp": fill.execution_timestamp.isoformat(),
            "symbol": fill.symbol,
            "side": fill.side.name,
            "quantity": fill.quantity,
            "price": fill.price,
            "total_cost": fill.total_cost,
        }
        for fill in strategy.fills
    ]
    output_path = Path(output_dir)
    nav_path = write_csv(
        output_path / "nav.csv",
        ["date", "nav", "drawdown", "daily_return", "benchmark_nav"],
        curve,
    )
    fills_path = write_csv(
        output_path / "fills.csv",
        [
            "signal_date",
            "fill_date",
            "execution_timestamp",
            "symbol",
            "side",
            "quantity",
            "price",
            "total_cost",
        ],
        fill_rows,
    )
    result = {
        "strategy": strategy_name,
        "start_date": dates[0].isoformat() if dates else None,
        "end_date": dates[-1].isoformat() if dates else None,
        "sessions": len(dates),
        "stats": stats,
        "benchmark_symbol": benchmark_symbol,
        "benchmark_coverage": {
            "covered_sessions": len(dates) - len(missing_benchmark_dates),
            "required_sessions": len(dates),
            "complete": benchmark_complete,
            "missing_dates": missing_benchmark_dates[:50],
        },
        "benchmark_total_return": benchmark_nav[-1] - 1.0 if benchmark_nav else None,
        "fills": len(strategy.fills),
        "timing_violations": strategy.timing_violations,
        "nav_file": nav_path.name,
        "fills_file": fills_path.name,
    }
    write_json(output_path / "backtest.json", result)
    return result


def _drawdown(nav: list[float], index: int, initial_cash: float) -> float:
    peak = max([initial_cash, *nav[: index + 1]])
    return nav[index] / peak - 1.0 if peak > 0 else 0.0
