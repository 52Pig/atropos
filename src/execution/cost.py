"""A-share transaction cost model.

Handles the asymmetric cost structure of Chinese stock markets:
- Stamp tax (印花税): only on SELL, 0.05% (since Aug 2023)
- Commission (佣金): both sides, typical institutional rate 0.025%, min 5 CNY
- Transfer fee (过户费): both sides, 0.001%
- Slippage: adverse price movement from execution
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math

from .order import OrderSide


@dataclass(frozen=True)
class FillCost:
    total: float
    commission: float
    stamp_tax: float
    transfer_fee: float

    @property
    def cost_per_share(self) -> float:
        return 0.0


class CostModel(ABC):
    """Abstract transaction cost calculator."""

    @abstractmethod
    def calculate(self, side: OrderSide, price: float, quantity: int) -> FillCost: ...


class AShareCostModel(CostModel):
    """Realistic A-share transaction costs.

    Configurable rates; defaults reflect institutional post-Aug-2023 rates.
    """

    def __init__(
        self,
        stamp_tax_rate: float = 0.0005,
        commission_rate: float = 0.00025,
        min_commission: float = 5.0,
        transfer_fee_rate: float = 0.00001,
    ):
        self.stamp_tax_rate = stamp_tax_rate
        self.commission_rate = commission_rate
        self.min_commission = min_commission
        self.transfer_fee_rate = transfer_fee_rate

    def calculate(self, side: OrderSide, price: float, quantity: int) -> FillCost:
        trade_value = price * quantity

        commission = max(trade_value * self.commission_rate, self.min_commission)
        stamp_tax = trade_value * self.stamp_tax_rate if side == OrderSide.SELL else 0.0
        transfer_fee = trade_value * self.transfer_fee_rate

        total = commission + stamp_tax + transfer_fee
        return FillCost(
            total=total,
            commission=commission,
            stamp_tax=stamp_tax,
            transfer_fee=transfer_fee,
        )


def stress_net_return(entry, exit_price, gross, trade):
    """Fixed 1,000-share, one-bp-per-side diagnostic using default fees."""
    import numpy as np

    model = AShareCostModel()

    def rate(price):
        value = price * 1000
        return (
            np.maximum(value * model.commission_rate, model.min_commission) / value
            + model.transfer_fee_rate
        )

    with np.errstate(invalid="ignore", divide="ignore"):
        cost = 1.0001 * (1 + rate(entry * 1.0001))
        proceeds = 0.9999 * (1 - rate(exit_price * 0.9999) - model.stamp_tax_rate)
        return np.where(trade, (1 + gross) * proceeds / cost - 1, np.nan)


class SlippageModel(ABC):
    """Models adverse price impact from order execution."""

    @abstractmethod
    def apply_slippage(
        self, side: OrderSide, price: float, quantity: int, daily_volume: int
    ) -> float:
        """Return adjusted execution price after slippage."""
        ...


class FixedSlippage(SlippageModel):
    """Add/Subtract a fixed basis point spread."""

    def __init__(self, bps: float = 0.5):
        self.rate = bps / 10000.0

    def apply_slippage(
        self, side: OrderSide, price: float, quantity: int, daily_volume: int
    ) -> float:
        if side == OrderSide.BUY:
            return price * (1 + self.rate)
        else:
            return price * (1 - self.rate)


class VolumeBasedSlippage(SlippageModel):
    """Square-root impact model based on volume participation rate."""

    def __init__(self, impact_factor: float = 0.1):
        self.impact_factor = impact_factor

    def apply_slippage(
        self, side: OrderSide, price: float, quantity: int, daily_volume: int
    ) -> float:
        if daily_volume <= 0:
            return price
        participation = quantity / daily_volume
        impact = self.impact_factor * math.sqrt(participation)
        if side == OrderSide.BUY:
            return price * (1 + impact)
        else:
            return price * (1 - impact)
