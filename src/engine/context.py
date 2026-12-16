"""BacktestContext: shared mutable state holder.

Acts as a namespace that handlers read from and write to, avoiding global
state while allowing decoupled components to share data. Holds references
to the data source, portfolio tracker, broker, risk model, and strategies.
"""

from dataclasses import dataclass, field
from datetime import date as DateType
from typing import Any, Optional


@dataclass
class BacktestContext:
    """Mutable context object shared across all backtest components."""

    # Injected before the run starts
    data_source: Any = None  # DataSource
    portfolio: Any = None  # PortfolioTracker
    broker: Any = None  # SimulatedBroker
    risk_limits: Any = None  # portfolio.risk_limits.RiskLimits
    strategy: Any = None  # Strategy
    config: Any = None  # BacktestConfig
    clock: Any = None  # SimulationClock
    bus: Any = None  # EventBus

    # Mutable state updated during the run
    current_date: Optional[DateType] = None
    previous_date: Optional[DateType] = None
    nav_series: list[tuple[DateType, float]] = field(default_factory=list)
    daily_returns: list[float] = field(default_factory=list)
    trade_log: list[Any] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    run_metadata: dict[str, Any] = field(default_factory=dict)
    stop_reason: str = ""

    def record_nav(self, d: DateType, value: float) -> None:
        self.nav_series.append((d, value))

    def record_return(self, ret: float) -> None:
        self.daily_returns.append(ret)

    def record_trade(self, trade: Any) -> None:
        self.trade_log.append(trade)
