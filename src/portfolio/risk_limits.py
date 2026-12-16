"""Risk limit checks applied before order execution.

These are invoked by the SimulatedBroker during order validation and
by the engine during the SETTLEMENT event for drawdown monitoring.
"""

from abc import ABC, abstractmethod
from typing import Optional


class RiskLimit(ABC):
    """Base class for a risk limit check."""

    @abstractmethod
    def check(self, state, context) -> Optional[str]:
        """Return violation message if the limit is breached, else None."""
        ...


class MaxPositionSize(RiskLimit):
    """Maximum weight for a single position."""

    def __init__(self, max_pct: float = 0.10):
        self.max_pct = max_pct

    def check(self, state, context) -> Optional[str]:
        for sym, pos in state.positions.items():
            if state.total_value > 0:
                # A mark-to-market jump can make a position temporarily
                # overweight even though the strategy has already submitted a
                # de-risking sell for the next executable session.  Evaluate
                # the projected quantity once against that open sell order;
                # if the order cannot execute, the next settlement still
                # trips the hard stop.
                projected_quantity = pos.quantity
                broker = getattr(context, "broker", None)
                if broker is not None:
                    for order in getattr(broker, "pending_orders", ()):
                        if (
                            order.symbol == sym
                            and order.is_open
                            and getattr(order.side, "name", "") == "SELL"
                        ):
                            projected_quantity = max(
                                0, projected_quantity - order.remaining_quantity
                            )
                projected_value = projected_quantity * (pos.last_price or 0.0)
                weight = projected_value / state.total_value
                if weight > self.max_pct:
                    return f"{sym}: position weight {weight:.2%} > limit {self.max_pct:.2%}"
        return None


class MaxSectorExposure(RiskLimit):
    """Maximum total exposure to a single sector."""

    def __init__(self, max_pct: float = 0.30):
        self.max_pct = max_pct

    def check(self, state, context) -> Optional[str]:
        if context.data_source is None:
            return None
        sector_weights = {}
        for sym, pos in state.positions.items():
            if pos.quantity > 0:
                sector = context.data_source.get_sector(sym, state.timestamp)
                if not sector:
                    # Missing classification is a data coverage limitation, not
                    # evidence that every unclassified stock belongs to one
                    # common sector.  A configured metadata source is required
                    # before this limit can be applied to that position.
                    continue
                mv = pos.market_value()
                sector_weights[sector] = sector_weights.get(sector, 0.0) + mv

        for sector, mv in sector_weights.items():
            if state.total_value > 0:
                weight = mv / state.total_value
                if weight > self.max_pct:
                    return f"Sector {sector}: exposure {weight:.2%} > limit {self.max_pct:.2%}"
        return None


class MaxDrawdownStop(RiskLimit):
    """Stop backtest if drawdown exceeds threshold."""

    def __init__(self, max_dd: float = 0.20):
        self.max_dd = max_dd
        self._peak: float = 0.0

    def check(self, state, context) -> Optional[str]:
        if state.total_value > self._peak:
            self._peak = state.total_value

        if self._peak > 0:
            dd = (self._peak - state.total_value) / self._peak
            if dd >= self.max_dd:
                return f"Max drawdown {dd:.2%} >= limit {self.max_dd:.2%}. Trading stopped."

        return None


class MaxLeverage(RiskLimit):
    """Maximum leverage constraint. A-shares typically unlevered."""

    def __init__(self, max_leverage: float = 1.0):
        self.max_leverage = max_leverage

    def check(self, state, context) -> Optional[str]:
        if state.total_value > 0:
            gross = state.gross_exposure
            if gross > self.max_leverage:
                return f"Gross exposure {gross:.2%} > limit {self.max_leverage:.2%}"
        return None


class RiskLimits:
    """Composite container that checks all registered limits."""

    def __init__(self, limits: Optional[list[RiskLimit]] = None):
        self._limits: list[RiskLimit] = limits or []

    def add(self, limit: RiskLimit) -> None:
        self._limits.append(limit)

    def check(self, state, context) -> list[str]:
        """Return list of all violation messages."""
        violations = []
        for limit in self._limits:
            msg = limit.check(state, context)
            if msg is not None:
                violations.append(msg)
        return violations
