"""Reusable construction of a deterministic backtest runtime.

Standalone runners used to repeat cost, fill, broker, portfolio, and risk
assembly. This module is the composition boundary for those components.
"""

from dataclasses import dataclass
from typing import Optional

from ..config import BacktestConfig
from market_data.csv_source import CsvDataSource
from market_data.prediction_source import PredictionDataSource
from engine.loop import BacktestEngine
from execution.broker import SimulatedBroker
from execution.cost import AShareCostModel, FixedSlippage, VolumeBasedSlippage
from execution.fill import NextBarCloseFill, NextBarOpenFill, NextBarVWAPFill
from portfolio.state import PortfolioTracker
from portfolio.risk_limits import MaxLeverage, MaxPositionSize, MaxSectorExposure, RiskLimits
from .model_strategy import ModelBasedStrategy


@dataclass
class BacktestRuntime:
    """Fully wired simulation components ready for a strategy."""

    config: BacktestConfig
    data_source: CsvDataSource
    portfolio: PortfolioTracker
    broker: SimulatedBroker
    engine: BacktestEngine

    def set_strategy(self, strategy) -> "BacktestRuntime":
        self.engine.set_strategy(strategy)
        return self

    def run(self):
        return self.engine.run()


def build_cost_model(config: BacktestConfig) -> AShareCostModel:
    return AShareCostModel(
        stamp_tax_rate=config.stamp_tax_rate,
        commission_rate=config.commission_rate,
        min_commission=config.min_commission,
        transfer_fee_rate=config.transfer_fee_rate,
    )


def build_fill_model(config: BacktestConfig, cost_model: AShareCostModel):
    slippage = (
        VolumeBasedSlippage(config.slippage_impact_factor)
        if config.slippage_model == "volume_based"
        else FixedSlippage(config.slippage_bps)
    )
    fill_models = {
        "next_open": NextBarOpenFill,
        "next_close": NextBarCloseFill,
        "next_vwap": NextBarVWAPFill,
    }
    try:
        fill_model_type = fill_models[config.fill_model]
    except KeyError as exc:
        raise ValueError(f"Unsupported fill_model: {config.fill_model!r}") from exc
    return fill_model_type(cost_model=cost_model, slippage_model=slippage)


def build_risk_limits(config: BacktestConfig) -> RiskLimits:
    limits = RiskLimits()
    if config.max_position_pct < 1.0:
        limits.add(MaxPositionSize(config.max_position_pct))
    if config.max_sector_pct < 1.0:
        limits.add(MaxSectorExposure(config.max_sector_pct))
    if config.max_leverage != 1.0:
        limits.add(MaxLeverage(config.max_leverage))
    return limits


def build_data_source(config: BacktestConfig) -> CsvDataSource:
    """Build the standard validated CSV data adapter from config."""
    return CsvDataSource(
        config.data_root,
        encoding=config.data_encoding,
        max_cached_symbols=max(50, len(config.universe or [])),
        volume_unit=config.volume_unit,
        price_adjustment=config.price_adjustment,
        sector_data_path=config.sector_data_path,
        point_in_time_fundamentals_path=config.point_in_time_fundamentals_path,
        historical_reference_path=config.historical_reference_path,
        corporate_actions_path=config.corporate_actions_path,
        data_quality_exclusions_path=config.data_quality_exclusions_path,
        exclude_st=config.exclude_st,
        exclude_suspended=config.exclude_suspended,
        strict=True,
    )


def build_model_strategy(
    config: BacktestConfig,
    prediction_source: PredictionDataSource,
    data_source: Optional[CsvDataSource] = None,
) -> ModelBasedStrategy:
    """Build the standard prediction-driven strategy from run configuration."""
    if data_source is not None:
        prediction_source.set_bar_data_source(data_source)

    strategy_config = config.strategy_config or {}
    return ModelBasedStrategy(
        prediction_source=prediction_source,
        top_k=strategy_config.get("top_k", 50),
        min_score=strategy_config.get("min_score", 50.0),
        rebalance_frequency=strategy_config.get("rebalance_frequency", "daily"),
        weighting=strategy_config.get("weighting", "equal"),
        score_column=strategy_config.get("score_column", "composite_score"),
        max_position_pct=config.max_position_pct,
        max_sector_pct=config.max_sector_pct,
        position_sizing_buffer=config.position_sizing_buffer,
        missing_prediction_policy=config.missing_prediction_policy,
        prediction_timing_mode=config.prediction_timing_mode,
    )


def build_runtime(
    config: BacktestConfig,
    *,
    data_source: Optional[CsvDataSource] = None,
    portfolio: Optional[PortfolioTracker] = None,
    broker: Optional[SimulatedBroker] = None,
) -> BacktestRuntime:
    """Build the standard data, portfolio, execution, and engine stack."""
    data_source = data_source or build_data_source(config)
    portfolio = portfolio or PortfolioTracker(initial_cash=config.initial_cash)
    if broker is None:
        cost_model = build_cost_model(config)
        broker = SimulatedBroker(
            fill_model=build_fill_model(config, cost_model),
            cost_model=cost_model,
            lot_size=config.lot_size,
            t1_settlement=config.t1_settlement,
            max_participation_rate=config.max_participation_rate,
            max_pending_sessions=config.max_pending_sessions,
        )

    engine = BacktestEngine(config)
    engine.set_data_source(data_source)
    engine.set_portfolio(portfolio)
    engine.set_broker(broker)
    engine.set_risk_limits(build_risk_limits(config))
    return BacktestRuntime(config, data_source, portfolio, broker, engine)
