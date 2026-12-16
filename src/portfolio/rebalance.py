"""Rebalance logic: converts target weights into concrete orders.

Handles lot-size rounding, cash constraints, and generates the list of
Order objects that will be submitted to the broker.
"""

import logging

from execution.order import Order, OrderType, OrderSide

logger = logging.getLogger(__name__)


class RebalanceLogic:
    """Converts (target_weights, current_weights) into buy/sell orders.

    Applies A-share trading rules:
    - Lot size rounding (default 100 shares)
    - Cash availability check
    - T+1 consideration for sells
    """

    LOT_SIZE = 100

    def __init__(
        self,
        lot_size: int = 100,
        cash_buffer: float = 0.01,  # 1% cash buffer
        min_trade_value: float = 5000.0,  # minimum trade 5000 CNY
    ):
        self.lot_size = lot_size
        self.cash_buffer = cash_buffer
        self.min_trade_value = min_trade_value

    def rebalance(
        self,
        target_weights: dict[str, float],
        current_weights: dict[str, float],
        prices: dict[str, float],
        total_value: float,
        cash: float,
        positions: dict,  # symbol -> Position
    ) -> list[Order]:
        """Generate orders to move from current weights to target weights.

        Args:
            target_weights: {symbol: target_weight}
            current_weights: {symbol: current_weight}
            prices: {symbol: current_price}
            total_value: total portfolio value
            cash: available cash
            positions: {symbol: Position}

        Returns:
            list of Order objects
        """
        all_symbols = set(target_weights) | set(current_weights)
        orders = []

        # Compute target value per symbol
        target_values = {}
        for sym in all_symbols:
            target_w = target_weights.get(sym, 0.0)
            target_values[sym] = target_w * total_value

        # Compute current market values
        current_values = {}
        for sym in all_symbols:
            cur_w = current_weights.get(sym, 0.0)
            current_values[sym] = cur_w * total_value

        # Calculate required buys and sells
        buys = []  # (symbol, target_value, current_value, delta_value)
        sells = []

        for sym in all_symbols:
            delta = target_values[sym] - current_values[sym]
            price = prices.get(sym, 0.0)
            if price <= 0:
                continue
            delta_shares = int(delta / price) if price > 0 else 0
            delta_shares = (delta_shares // self.lot_size) * self.lot_size

            if delta_shares > 0:
                trade_value = delta_shares * price
                if trade_value >= self.min_trade_value:
                    buys.append((sym, delta_shares, price, trade_value))
            elif delta_shares < 0:
                sell_shares = -delta_shares
                # Can we sell this many? Check settled position
                pos = positions.get(sym)
                settled = pos.settled_quantity if pos else 0
                sell_shares = min(sell_shares, settled)
                sell_shares = (sell_shares // self.lot_size) * self.lot_size
                if sell_shares > 0:
                    trade_value = sell_shares * price
                    if trade_value >= self.min_trade_value:
                        sells.append((sym, sell_shares, price, trade_value))

        # Sort sells by trade value descending (largest sells first to free up cash)
        sells.sort(key=lambda x: x[3], reverse=True)

        # Calculate available cash
        total_buy_value = sum(b[3] for b in buys)
        sell_proceeds = sum(s[3] for s in sells)
        available_cash = cash + sell_proceeds
        target_cash_buffer = total_value * self.cash_buffer
        max_buy_value = available_cash - target_cash_buffer

        # Scale down buys if needed
        if total_buy_value > max_buy_value and total_buy_value > 0:
            scale = max_buy_value / total_buy_value
            scaled_buys = []
            for sym, shares, price, value in buys:
                new_shares = int(shares * scale)
                new_shares = (new_shares // self.lot_size) * self.lot_size
                if new_shares > 0:
                    new_value = new_shares * price
                    if new_value >= self.min_trade_value:
                        scaled_buys.append((sym, new_shares, price, new_value))
            buys = scaled_buys

        # Generate sell orders
        for sym, shares, price, value in sells:
            orders.append(
                Order(
                    order_id="",  # filled by OrderManager
                    symbol=sym,
                    side=OrderSide.SELL,
                    quantity=shares,
                    order_type=OrderType.MARKET,
                )
            )

        # Generate buy orders
        for sym, shares, price, value in buys:
            orders.append(
                Order(
                    order_id="",
                    symbol=sym,
                    side=OrderSide.BUY,
                    quantity=shares,
                    order_type=OrderType.MARKET,
                )
            )

        return orders

    def liquidate_all(
        self,
        positions: dict,
        prices: dict[str, float],
    ) -> list[Order]:
        """Generate orders to liquidate all positions."""
        orders = []
        for sym, pos in positions.items():
            if pos.settled_quantity > 0 and sym in prices:
                shares = (pos.settled_quantity // self.lot_size) * self.lot_size
                if shares > 0:
                    orders.append(
                        Order(
                            order_id="",
                            symbol=sym,
                            side=OrderSide.SELL,
                            quantity=shares,
                            order_type=OrderType.MARKET,
                        )
                    )
        return orders
