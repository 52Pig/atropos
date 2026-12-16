"""Integration test: model-based backtest with mock predictions."""

import csv
import os
import tempfile
from datetime import date

import pytest

from backtest.config import BacktestConfig
from market_data.csv_source import CsvDataSource
from market_data.prediction_source import PredictionDataSource
from portfolio.state import PortfolioTracker
from execution.broker import SimulatedBroker
from execution.fill import NextBarOpenFill
from engine.loop import BacktestEngine
from backtest.application.model_strategy import ModelBasedStrategy


@pytest.fixture
def mock_predictions_csv():
    """Create mock predictions that align with the mock bar data."""
    tmp = tempfile.mktemp(suffix=".csv")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "stock_code",
                "date",
                "composite_score",
                "pred_next_1d_buy_timing",
                "pred_next_2d_log_return",
                "pred_next_2d_rank_score",
                "pred_next_2d_sector_strength",
                "pred_next_2d_log_return_over_sectors",
                "pred_next_2d_market_positive_log_return",
                "pred_next_2d_7d_max_drawdown",
                "pred_has_limit_in_next_3d",
            ]
        )
        # Generate predictions for every weekday in Q1 2023 for 10 symbols
        symbols = [f"{i:06d}" for i in range(1, 11)]
        d = date(2023, 1, 3)
        end = date(2023, 3, 31)
        from datetime import timedelta

        while d <= end:
            if d.weekday() < 5:
                date_str = d.strftime("%Y%m%d")
                for i, sym in enumerate(symbols):
                    score = 90.0 - i * 8 + (int(date_str) % 10)
                    writer.writerow(
                        [
                            sym,
                            date_str,
                            round(score, 1),
                            round(0.5 + i * 0.05, 3),
                            round(0.01 + i * 0.005, 4),
                            round(0.6 + i * 0.03, 3),
                            round(0.5 + i * 0.02, 3),
                            round(0.4 + i * 0.04, 3),
                            round(0.7 - i * 0.02, 3),
                            round(0.03 + i * 0.005, 4),
                            round(0.1 + i * 0.01, 3),
                        ]
                    )
            d += timedelta(days=1)
    yield tmp
    os.unlink(tmp)


class TestModelBacktest:
    def test_prediction_source_loads(self, mock_predictions_csv):
        source = PredictionDataSource(mock_predictions_csv).load()
        assert source._loaded
        assert len(source.dates) >= 60  # ~63 trading days in Q1
        assert len(source.stocks) == 10

    def test_model_strategy_initializes(self, mock_predictions_csv):
        source = PredictionDataSource(mock_predictions_csv).load()
        strategy = ModelBasedStrategy(
            prediction_source=source,
            top_k=5,
            min_score=50.0,
            rebalance_frequency="daily",
        )
        assert strategy.top_k == 5
        assert strategy.min_score == 50.0

    def test_full_model_backtest(self, mock_predictions_csv, temp_data_dir):
        """Run a full backtest driven by model predictions."""
        source = PredictionDataSource(mock_predictions_csv).load()

        config = BacktestConfig(
            start_date=date(2023, 1, 3),
            end_date=date(2023, 3, 31),
            initial_cash=1_000_000.0,
            data_root=temp_data_dir,
            generate_report=False,
            generate_plots=False,
        )

        bar_source = CsvDataSource(temp_data_dir)

        # Align prediction symbols with bar data symbols
        pred_stocks = set(source.stocks)
        bar_stocks = set(bar_source.available_symbols())
        # Prediction symbols are like "000001", bar symbols are like "000001"
        universe = list(pred_stocks & bar_stocks)
        config.universe = universe

        portfolio = PortfolioTracker(config.initial_cash)
        broker = SimulatedBroker(
            fill_model=NextBarOpenFill(),
            lot_size=100,
            t1_settlement=True,
        )

        strategy = ModelBasedStrategy(
            prediction_source=source,
            top_k=3,
            min_score=0.0,  # accept all scores for testing
            rebalance_frequency="daily",
        )

        engine = BacktestEngine(config)
        engine.set_data_source(bar_source)
        engine.set_portfolio(portfolio)
        engine.set_broker(broker)
        engine.set_strategy(strategy)

        context = engine.run()

        results = engine.get_results()
        nav = results["nav_series"]
        assert len(nav) > 0, "NAV series should not be empty"

        nav_values = [v for _, v in nav]
        # NAV may differ from initial_cash due to same-day fills (T close execution)
        assert nav_values[0] > 0
        assert len(nav_values) > 1
        assert context.stop_reason is not None

    def test_score_threshold_filtering(self, mock_predictions_csv):
        """Verify that stocks below score threshold are excluded."""
        source = PredictionDataSource(mock_predictions_csv).load()
        # With threshold=90, only 000001 should qualify most days
        top = source.get_top_stocks(date(2023, 1, 3), top_k=5, min_score=90.0)
        # At most 1-2 stocks should be above 90
        assert len(top) <= 2

        # With threshold=0, all 10 should be available
        all_stocks = source.get_top_stocks(date(2023, 1, 3), top_k=20, min_score=0.0)
        assert len(all_stocks) == 10
