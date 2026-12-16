"""Fill simulation models.

Determines how and at what price pending orders get executed against market data.

For daily backtesting, the default model fills at the next bar's open price,
which naturally enforces the T+1 delay (orders placed today execute tomorrow).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date as DateType, datetime, time
from typing import Optional

from .order import Order, OrderSide
from .cost import AShareCostModel, SlippageModel, FixedSlippage
from .market_rules import (
    price_limit_blocks_fill as _market_price_limit_blocks_fill,
)


# Keep the fill-level helper available to callers that use the public API.
def price_limit_blocks_fill(order: Order, fill_price: float, prev_close: Optional[float]) -> bool:
    """Backward-compatible wrapper for the historical helper signature."""
    return _market_price_limit_blocks_fill(order.side, order.symbol, fill_price, prev_close)


@dataclass(frozen=True)
class Fill:
    """A confirmed trade execution."""

    order_id: str
    symbol: str
    side: OrderSide
    quantity: int
    price: float
    commission: float
    stamp_tax: float
    transfer_fee: float
    timestamp: DateType
    remaining_quantity: int
    execution_timestamp: Optional[datetime] = None
    client_order_id: Optional[str] = None
    broker_order_id: Optional[str] = None
    fill_id: Optional[str] = None

    @property
    def total_cost(self) -> float:
        return self.commission + self.stamp_tax + self.transfer_fee

    @property
    def trade_value(self) -> float:
        return self.price * self.quantity

    @property
    def net_value(self) -> float:
        sign = 1 if self.side == OrderSide.BUY else -1
        return sign * (self.trade_value + self.total_cost)


class FillModel(ABC):
    """Abstract model for simulating order execution."""

    @abstractmethod
    def simulate_fill(
        self,
        order: Order,
        bar_data: dict,  # symbol -> Bar for the current timestamp
        prev_close: Optional[float] = None,
    ) -> Optional[Fill]:
        """Attempt to fill an order given current market data.

        Args:
            order: the pending order
            bar_data: dict mapping symbol -> Bar for current timestamp
            prev_close: previous day's close for order.symbol, used to
                enforce A-share price-limit bands. None disables the check.

        Returns:
            Fill if executed, None if order should remain pending.
        """
        ...


class NextBarOpenFill(FillModel):
    """Fills orders at the next bar's open price.

    This is the standard model for daily backtesting: orders placed based
    on today's close signal are executed at tomorrow's open, reflecting
    the T+1 nature of A-share trading.
    """

    execution_time = time(9, 30)

    def __init__(
        self,
        cost_model: Optional[AShareCostModel] = None,
        slippage_model: Optional[SlippageModel] = None,
    ):
        self.cost_model = cost_model or AShareCostModel()
        self.slippage_model = slippage_model or FixedSlippage()

    def simulate_fill(
        self,
        order: Order,
        bar_data: dict,
        prev_close: Optional[float] = None,
    ) -> Optional[Fill]:
        bar = bar_data.get(order.symbol)
        if bar is None:
            return None

        # Use open price for next-bar fill
        fill_price = bar.open
        if fill_price <= 0:
            return None

        # A-share price-limit band: no counterparty available at the limit
        if _market_price_limit_blocks_fill(
            order.side,
            order.symbol,
            fill_price,
            prev_close,
            trade_date=bar.date,
            is_st=getattr(order, "is_st", False),
        ):
            return None

        # Apply slippage
        vol = bar.volume if hasattr(bar, "volume") else 0
        fill_price = self.slippage_model.apply_slippage(
            order.side, fill_price, order.remaining_quantity, vol
        )

        # For LIMIT orders, check price condition
        if order.order_type.name == "LIMIT" and order.limit_price is not None:
            if order.side == OrderSide.BUY and fill_price > order.limit_price:
                return None
            if order.side == OrderSide.SELL and fill_price < order.limit_price:
                return None

        # Calculate costs
        cost = self.cost_model.calculate(order.side, fill_price, order.remaining_quantity)

        remaining = 0
        return Fill(
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            quantity=order.remaining_quantity,
            price=fill_price,
            commission=cost.commission,
            stamp_tax=cost.stamp_tax,
            transfer_fee=cost.transfer_fee,
            timestamp=bar.date,
            remaining_quantity=remaining,
            execution_timestamp=datetime.combine(bar.date, self.execution_time),
            client_order_id=order.client_order_id,
            broker_order_id=order.broker_order_id,
        )


class NextBarVWAPFill(FillModel):
    """Fills at volume-weighted average price of the bar (approximated).

    Uses (open+high+low+close)/4 as a VWAP proxy within the daily bar.
    """

    execution_time = time(15, 0)

    def __init__(
        self,
        cost_model: Optional[AShareCostModel] = None,
        slippage_model: Optional[SlippageModel] = None,
    ):
        self.cost_model = cost_model or AShareCostModel()
        self.slippage_model = slippage_model or FixedSlippage()

    def simulate_fill(
        self,
        order: Order,
        bar_data: dict,
        prev_close: Optional[float] = None,
    ) -> Optional[Fill]:
        bar = bar_data.get(order.symbol)
        if bar is None:
            return None

        fill_price = (bar.open + bar.high + bar.low + bar.close) / 4.0
        if fill_price <= 0:
            return None

        if _market_price_limit_blocks_fill(
            order.side,
            order.symbol,
            fill_price,
            prev_close,
            trade_date=bar.date,
            is_st=getattr(order, "is_st", False),
        ):
            return None

        vol = bar.volume if hasattr(bar, "volume") else 0
        fill_price = self.slippage_model.apply_slippage(
            order.side, fill_price, order.remaining_quantity, vol
        )

        if order.order_type.name == "LIMIT" and order.limit_price is not None:
            if order.side == OrderSide.BUY and fill_price > order.limit_price:
                return None
            if order.side == OrderSide.SELL and fill_price < order.limit_price:
                return None

        cost = self.cost_model.calculate(order.side, fill_price, order.remaining_quantity)

        return Fill(
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            quantity=order.remaining_quantity,
            price=fill_price,
            commission=cost.commission,
            stamp_tax=cost.stamp_tax,
            transfer_fee=cost.transfer_fee,
            timestamp=bar.date,
            remaining_quantity=0,
            execution_timestamp=datetime.combine(bar.date, self.execution_time),
            client_order_id=order.client_order_id,
            broker_order_id=order.broker_order_id,
        )


class NextBarCloseFill(FillModel):
    """Fills orders at the next bar's close price (尾盘收盘价成交).

    Models the strategy: predict on day T → buy at T+1 close → sell at T+2 close.
    Uses close price for both buy and sell fills, reflecting end-of-day execution.
    """

    execution_time = time(15, 0)

    def __init__(
        self,
        cost_model: Optional[AShareCostModel] = None,
        slippage_model: Optional[SlippageModel] = None,
    ):
        self.cost_model = cost_model or AShareCostModel()
        self.slippage_model = slippage_model or FixedSlippage()

    def simulate_fill(
        self,
        order: Order,
        bar_data: dict,
        prev_close: Optional[float] = None,
    ) -> Optional[Fill]:
        bar = bar_data.get(order.symbol)
        if bar is None:
            return None

        # Use close price for end-of-day fill
        fill_price = bar.close
        if fill_price <= 0:
            return None

        if _market_price_limit_blocks_fill(
            order.side,
            order.symbol,
            fill_price,
            prev_close,
            trade_date=bar.date,
            is_st=getattr(order, "is_st", False),
        ):
            return None

        # Apply slippage
        vol = bar.volume if hasattr(bar, "volume") else 0
        fill_price = self.slippage_model.apply_slippage(
            order.side, fill_price, order.remaining_quantity, vol
        )

        # For LIMIT orders, check price condition
        if order.order_type.name == "LIMIT" and order.limit_price is not None:
            if order.side == OrderSide.BUY and fill_price > order.limit_price:
                return None
            if order.side == OrderSide.SELL and fill_price < order.limit_price:
                return None

        cost = self.cost_model.calculate(order.side, fill_price, order.remaining_quantity)

        return Fill(
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            quantity=order.remaining_quantity,
            price=fill_price,
            commission=cost.commission,
            stamp_tax=cost.stamp_tax,
            transfer_fee=cost.transfer_fee,
            timestamp=bar.date,
            remaining_quantity=0,
            execution_timestamp=datetime.combine(bar.date, self.execution_time),
            client_order_id=order.client_order_id,
            broker_order_id=order.broker_order_id,
        )
