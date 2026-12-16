"""Backtest use cases, configuration, and command-line entry points."""

__version__ = "0.1.0"

from .config import BacktestConfig
from .application.backtest import run_backtest
from engine import (
    Event,
    EventType,
    EventBus,
    SimulationClock,
    Frequency,
    BacktestContext,
    BacktestEngine,
    Strategy,
)
from market_data import (
    Bar,
    FundamentalRecord,
    CorporateAction,
    DataSource,
    CsvDataSource,
    DataValidator,
    ValidationReport,
)
from portfolio import (
    Position,
    PortfolioState,
    PortfolioTracker,
    PortfolioOptimizer,
    EqualWeightOptimizer,
)

__all__ = [
    "__version__",
    "BacktestConfig",
    "run_backtest",
    "Event",
    "EventType",
    "EventBus",
    "SimulationClock",
    "Frequency",
    "BacktestContext",
    "BacktestEngine",
    "Strategy",
    "Bar",
    "FundamentalRecord",
    "CorporateAction",
    "DataSource",
    "CsvDataSource",
    "DataValidator",
    "ValidationReport",
    "Position",
    "PortfolioState",
    "PortfolioTracker",
    "PortfolioOptimizer",
    "EqualWeightOptimizer",
]
