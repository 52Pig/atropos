from datetime import date

from backtest.application.factory import (
    build_cost_model,
    build_data_source,
    build_fill_model,
    build_model_strategy,
    build_risk_limits,
    build_runtime,
)
from backtest.config import BacktestConfig
from market_data.prediction_source import PredictionDataSource


def test_factory_builds_the_standard_runtime(tmp_path):
    config = BacktestConfig(
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 2),
        data_root=str(tmp_path),
        generate_report=False,
        generate_plots=False,
    )

    cost_model = build_cost_model(config)
    fill_model = build_fill_model(config, cost_model)
    data_source = build_data_source(config)
    runtime = build_runtime(config, data_source=data_source)

    assert runtime.data_source is data_source
    assert runtime.portfolio.cash == config.initial_cash
    assert runtime.broker.fill_model.__class__ is fill_model.__class__
    assert runtime.engine.context.risk_limits is not None
    assert build_risk_limits(config)._limits


def test_factory_builds_configured_next_close_fill():
    config = BacktestConfig(fill_model="next_close")

    fill_model = build_fill_model(config, build_cost_model(config))

    assert fill_model.__class__.__name__ == "NextBarCloseFill"


def test_factory_rejects_unsupported_fill_model():
    config = BacktestConfig(fill_model="unknown")

    try:
        build_fill_model(config, build_cost_model(config))
    except ValueError as exc:
        assert "Unsupported fill_model" in str(exc)
    else:
        raise AssertionError("unsupported fill models must not silently fall back")


def test_model_strategy_factory_applies_config_and_bar_source(tmp_path):
    config = BacktestConfig(
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 2),
        data_root=str(tmp_path),
        strategy_config={
            "top_k": 12,
            "min_score": 3.5,
            "rebalance_frequency": "weekly",
            "weighting": "alpha_proportional",
            "score_column": "rank_score",
        },
        max_position_pct=0.08,
        max_sector_pct=0.25,
        position_sizing_buffer=0.85,
        missing_prediction_policy="hold",
        prediction_timing_mode="after_close",
    )
    prediction_source = PredictionDataSource(str(tmp_path / "predictions.csv"))
    data_source = build_data_source(config)

    strategy = build_model_strategy(config, prediction_source, data_source)

    assert strategy.prediction_source is prediction_source
    assert prediction_source._bar_source is data_source
    assert strategy.top_k == 12
    assert strategy.min_score == 3.5
    assert strategy.rebalance_frequency == "weekly"
    assert strategy.weighting == "alpha_proportional"
    assert strategy.score_column == "rank_score"
    assert strategy.max_position_pct == 0.08
    assert strategy.max_sector_pct == 0.25
    assert strategy.position_sizing_buffer == 0.85
    assert strategy.missing_prediction_policy == "hold"
    assert strategy.prediction_timing_mode == "after_close"
