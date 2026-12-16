"""Portfolio state tracking: positions, cash, NAV, and P&L.

The PortfolioTracker is the single source of truth for the backtest's
financial state. Every component reads from or writes to it.
"""

from dataclasses import dataclass, field
from datetime import date as DateType
import math
from typing import Optional


@dataclass
class Position:
    """Current holding in a single symbol."""

    symbol: str
    quantity: int = 0  # total shares held
    avg_cost: float = 0.0  # weighted average cost per share
    settled_quantity: int = 0  # shares available for sale (T+1: excludes today's buys)
    realized_pnl: float = 0.0
    last_price: Optional[float] = None  # price used for the most recent mark-to-market

    def market_value(self, current_price: Optional[float] = None) -> float:
        if current_price is None:
            current_price = self.last_price
        if current_price is None or self.quantity == 0:
            return 0.0
        return self.quantity * current_price

    def unrealized_pnl(self, current_price: Optional[float] = None) -> float:
        if current_price is None or self.quantity == 0:
            return 0.0
        return self.quantity * (current_price - self.avg_cost)

    def update_buy(self, quantity: int, price: float) -> None:
        """Update average cost after a buy."""
        prev_value = self.quantity * self.avg_cost
        self.quantity += quantity
        if self.quantity > 0:
            self.avg_cost = (prev_value + quantity * price) / self.quantity
        # settled_quantity is NOT incremented here; broker does it on settlement

    def update_sell(self, quantity: int, price: float) -> None:
        """Update position after a sell."""
        if quantity > self.quantity:
            quantity = self.quantity
        if quantity > self.settled_quantity:
            raise ValueError("cannot sell unsettled shares")
        self.realized_pnl += quantity * (price - self.avg_cost)
        self.quantity -= quantity
        self.settled_quantity -= quantity
        if self.quantity == 0:
            self.avg_cost = 0.0

    @property
    def is_long(self) -> bool:
        return self.quantity > 0

    @property
    def is_flat(self) -> bool:
        return self.quantity == 0


@dataclass
class PortfolioState:
    """Snapshot of portfolio state at a point in time."""

    timestamp: DateType
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)
    total_value: float = 0.0
    daily_pnl: float = 0.0
    cumulative_pnl: float = 0.0
    daily_return: float = 0.0
    previous_total: float = 0.0

    @property
    def gross_exposure(self) -> float:
        long_value = sum(p.market_value() for p in self.positions.values() if p.quantity > 0)
        return long_value / self.total_value if self.total_value > 0 else 0.0

    @property
    def net_exposure(self) -> float:
        net_value = sum(p.market_value() for p in self.positions.values())
        return net_value / self.total_value if self.total_value > 0 else 0.0

    @property
    def position_count(self) -> int:
        return sum(1 for p in self.positions.values() if p.quantity > 0)


@dataclass
class Trade:
    """Completed round-trip trade record for analysis."""

    symbol: str
    entry_date: DateType
    exit_date: DateType
    entry_price: float
    exit_price: float
    quantity: int
    gross_pnl: float
    net_pnl: float  # after all costs
    return_pct: float
    holding_days: int
    side: str = "long"

    @property
    def trade_value(self) -> float:
        """Notional value used by turnover and execution reports."""
        return abs(self.entry_price * self.quantity) + abs(self.exit_price * self.quantity)


class PortfolioTracker:
    """Tracks portfolio positions, cash, and NAV over the backtest."""

    def __init__(self, initial_cash: float = 10_000_000.0):
        self._initial_cash = initial_cash
        self.cash: float = initial_cash
        self._positions: dict[str, Position] = {}
        self._state_history: list[PortfolioState] = []
        self._previous_total: float = initial_cash
        self._cumulative_pnl: float = 0.0

        # Trade tracking
        self._trade_log: list[Trade] = []
        self._open_trades: dict[str, list[dict]] = {}  # symbol -> [{entry details}]
        self._applied_fill_ids: set[str] = set()

    def get_position(self, symbol: str) -> Optional[Position]:
        return self._positions.get(symbol)

    def get_or_create_position(self, symbol: str) -> Position:
        if symbol not in self._positions:
            self._positions[symbol] = Position(symbol=symbol)
        return self._positions[symbol]

    def positions(self) -> dict[str, Position]:
        return self._positions

    def active_positions(self) -> dict[str, Position]:
        return {s: p for s, p in self._positions.items() if p.quantity > 0}

    def apply_fill(self, fill) -> bool:
        """Apply a fill to the portfolio: update cash and position."""
        from execution.order import OrderSide

        fill_id = getattr(fill, "fill_id", None)
        if not fill_id:
            fill_id = (
                f"{getattr(fill, 'order_id', '')}:{getattr(fill, 'timestamp', '')}:"
                f"{getattr(fill, 'quantity', '')}:{getattr(fill, 'price', '')}"
            )
        if fill_id in self._applied_fill_ids:
            return False
        self._applied_fill_ids.add(fill_id)
        pos = self.get_or_create_position(fill.symbol)
        trade_value = fill.price * fill.quantity
        total_cost = fill.commission + fill.stamp_tax + fill.transfer_fee

        if fill.side == OrderSide.BUY:
            self.cash -= trade_value + total_cost
            pos.update_buy(fill.quantity, fill.price)
            # Record open trade
            if fill.symbol not in self._open_trades:
                self._open_trades[fill.symbol] = []
            self._open_trades[fill.symbol].append(
                {
                    "entry_date": fill.timestamp,
                    "entry_price": fill.price,
                    "quantity": fill.quantity,
                    "commission": total_cost,
                }
            )
        else:
            self.cash += trade_value - total_cost
            # Match against open trades (FIFO)
            self._match_sells_to_trades(fill)
            pos.update_sell(fill.quantity, fill.price)

        if pos.quantity == 0:
            del self._positions[fill.symbol]
        return True

    def apply_cash_dividend(self, action) -> float:
        """Credit an ex-date dividend to shares held before the open."""
        pos = self._positions.get(action.symbol)
        if pos is None or pos.quantity <= 0:
            return 0.0
        eligible = max(0, pos.settled_quantity)
        amount = eligible * float(action.cash_dividend)
        self.cash += amount
        return amount

    def apply_corporate_action(self, action, rights_mode: str = "subscribe") -> dict:
        """Apply an ex-date action before open and return an audit record.

        Entitlements are based on the previous session's settled quantity.
        Rights issues are explicit: automatic subscription is performed only
        when ``rights_mode='subscribe'`` and sufficient cash is available;
        incomplete input raises instead of silently dropping the entitlement.
        """
        errors = action.validate() if hasattr(action, "validate") else []
        if errors:
            raise ValueError(f"Invalid corporate action: {', '.join(errors)}")
        pos = self._positions.get(action.symbol)
        if pos is None or pos.quantity <= 0:
            return {
                "symbol": action.symbol,
                "eligible_quantity": 0,
                "cash_dividend": 0.0,
                "rights_quantity": 0,
            }

        action_type = str(action.action_type).lower()
        eligible = max(0, int(pos.settled_quantity))
        old_value = pos.quantity * pos.avg_cost
        old_quantity = pos.quantity
        cash_dividend = eligible * float(action.cash_dividend)

        # Preflight rights issues before changing cash, quantity, or cost basis.
        # A rejected or underfunded rights issue must be atomic; otherwise a
        # caller could observe a dividend credit even though the action failed.
        rights_quantity = 0
        rights_cost = 0.0
        if action_type == "rights":
            if rights_mode not in {"subscribe", "reject"}:
                raise ValueError(
                    f"Unsupported rights_mode={rights_mode!r}; refusing silent rights omission"
                )
            rights_quantity = int(math.floor(eligible * action.rights_ratio + 1e-12))
            if rights_quantity <= 0:
                raise ValueError(f"Rights issue has no whole-share entitlement for {action.symbol}")
            if rights_mode == "reject":
                raise ValueError(
                    f"Rights issue requires explicit subscription for {action.symbol}; "
                    "corporate_action_rights_mode=reject"
                )
            rights_cost = rights_quantity * action.rights_price
            if self.cash + cash_dividend < rights_cost:
                raise ValueError(
                    f"Insufficient cash for rights issue {action.symbol}: "
                    f"need {rights_cost:.2f}, available {self.cash + cash_dividend:.2f}"
                )

        self.cash += cash_dividend

        if action_type in {"split", "bonus"} and action.split_ratio > 0:
            pos.quantity = int(math.floor(pos.quantity * action.split_ratio + 1e-12))
            pos.settled_quantity = int(
                math.floor(pos.settled_quantity * action.split_ratio + 1e-12)
            )
        if action.share_dividend > 0:
            extra = int(math.floor(eligible * action.share_dividend + 1e-12))
            pos.quantity += extra
            pos.settled_quantity += extra

        if action_type == "rights":
            self.cash -= rights_cost
            pos.quantity += rights_quantity
            pos.settled_quantity += rights_quantity
            old_value += rights_cost

        if pos.quantity > 0:
            pos.avg_cost = old_value / pos.quantity
        return {
            "symbol": action.symbol,
            "eligible_quantity": eligible,
            "cash_dividend": cash_dividend,
            "rights_quantity": rights_quantity,
            "old_quantity": old_quantity,
            "new_quantity": pos.quantity,
        }

    def _match_sells_to_trades(self, fill) -> None:
        """FIFO match sells against open buy records to create Trade records."""
        if fill.symbol not in self._open_trades:
            return
        remaining = fill.quantity
        while remaining > 0 and self._open_trades[fill.symbol]:
            entry = self._open_trades[fill.symbol][0]
            matched = min(remaining, entry["quantity"])
            entry_qty = entry["quantity"]

            gross_pnl = matched * (fill.price - entry["entry_price"])
            # Prorated commission
            buy_cost = entry["commission"] * matched / entry_qty if entry_qty > 0 else 0
            sell_cost = fill.total_cost * matched / fill.quantity if fill.quantity > 0 else 0
            net_pnl = gross_pnl - buy_cost - sell_cost

            holding_days = (fill.timestamp - entry["entry_date"]).days
            rtn = (
                (fill.price - entry["entry_price"]) / entry["entry_price"]
                if entry["entry_price"] > 0
                else 0
            )

            trade = Trade(
                symbol=fill.symbol,
                entry_date=entry["entry_date"],
                exit_date=fill.timestamp,
                entry_price=entry["entry_price"],
                exit_price=fill.price,
                quantity=matched,
                gross_pnl=gross_pnl,
                net_pnl=net_pnl,
                return_pct=rtn,
                holding_days=holding_days,
                side="long",
            )
            self._trade_log.append(trade)

            remaining -= matched
            entry["quantity"] -= matched
            if entry["quantity"] <= 0:
                self._open_trades[fill.symbol].pop(0)

        if not self._open_trades.get(fill.symbol):
            del self._open_trades[fill.symbol]

    def mark_to_market(self, timestamp: DateType, prices: dict[str, float]) -> PortfolioState:
        """Mark all positions to market prices and record a PortfolioState snapshot."""
        total_market_value = 0.0
        position_snapshot = {}

        for sym, pos in self._positions.items():
            price = prices.get(sym)
            # Suspended stocks (停牌) have no price today; market_value() falls
            # back to the position's last known price instead of zero.
            total_market_value += pos.market_value(price)
            if price is not None:
                # Persist onto the live position, not just the snapshot copy,
                # so the next mark_to_market() call still has a fallback price
                # if this symbol goes missing from `prices` again.
                pos.last_price = price
            position_snapshot[sym] = Position(
                symbol=pos.symbol,
                quantity=pos.quantity,
                avg_cost=pos.avg_cost,
                settled_quantity=pos.settled_quantity,
                realized_pnl=pos.realized_pnl,
                last_price=pos.last_price,
            )

        total_value = self.cash + total_market_value
        daily_pnl = total_value - self._previous_total
        self._cumulative_pnl = total_value - self._initial_cash
        daily_return = (total_value / self._previous_total - 1) if self._previous_total > 0 else 0.0

        state = PortfolioState(
            timestamp=timestamp,
            cash=self.cash,
            positions=position_snapshot,
            total_value=total_value,
            daily_pnl=daily_pnl,
            cumulative_pnl=self._cumulative_pnl,
            daily_return=daily_return,
            previous_total=self._previous_total,
        )

        self._state_history.append(state)
        self._previous_total = total_value
        return state

    def get_trade_log(self) -> list[Trade]:
        return self._trade_log

    def position_weights(self, prices: dict[str, float]) -> dict[str, float]:
        """Return current position weights based on market prices."""
        total = sum(
            pos.market_value(prices.get(sym))
            for sym, pos in self._positions.items()
            if pos.quantity > 0
        )
        total += self.cash
        if total <= 0:
            return {}
        weights = {}
        for sym, pos in self._positions.items():
            if pos.quantity > 0:
                mv = pos.market_value(prices.get(sym))
                weights[sym] = mv / total
        return weights

    def history(self) -> list[PortfolioState]:
        return self._state_history

    def snapshot(self) -> dict:
        """Serialize mutable portfolio state for restart or reconciliation."""
        positions = {}
        for symbol, pos in self._positions.items():
            positions[symbol] = {
                "symbol": pos.symbol,
                "quantity": pos.quantity,
                "avg_cost": pos.avg_cost,
                "settled_quantity": pos.settled_quantity,
                "realized_pnl": pos.realized_pnl,
                "last_price": pos.last_price,
            }
        open_trades = {}
        for symbol, entries in self._open_trades.items():
            open_trades[symbol] = [
                {**entry, "entry_date": entry["entry_date"].isoformat()} for entry in entries
            ]
        return {
            "initial_cash": self._initial_cash,
            "cash": self.cash,
            "positions": positions,
            "previous_total": self._previous_total,
            "cumulative_pnl": self._cumulative_pnl,
            "open_trades": open_trades,
            "trade_log": [
                {
                    **trade.__dict__,
                    "entry_date": trade.entry_date.isoformat(),
                    "exit_date": trade.exit_date.isoformat(),
                }
                for trade in self._trade_log
            ],
            "applied_fill_ids": sorted(self._applied_fill_ids),
            "state_history": [
                {
                    "timestamp": state.timestamp.isoformat(),
                    "cash": state.cash,
                    "positions": {
                        symbol: position.__dict__ for symbol, position in state.positions.items()
                    },
                    "total_value": state.total_value,
                    "daily_pnl": state.daily_pnl,
                    "cumulative_pnl": state.cumulative_pnl,
                    "daily_return": state.daily_return,
                    "previous_total": state.previous_total,
                }
                for state in self._state_history
            ],
        }

    def reconciliation_snapshot(self) -> dict:
        """Minimal account view suitable for broker reconciliation."""
        return {
            "cash": self.cash,
            "positions": {
                symbol: {
                    "quantity": position.quantity,
                    "settled_quantity": position.settled_quantity,
                }
                for symbol, position in self._positions.items()
            },
        }

    def restore(self, snapshot: dict) -> None:
        """Restore mutable state from :meth:`snapshot`."""
        self._initial_cash = float(snapshot.get("initial_cash", self._initial_cash))
        self.cash = float(snapshot.get("cash", self._initial_cash))
        self._previous_total = float(snapshot.get("previous_total", self.cash))
        self._cumulative_pnl = float(snapshot.get("cumulative_pnl", 0.0))
        self._positions = {
            symbol: Position(**data) for symbol, data in snapshot.get("positions", {}).items()
        }
        self._open_trades = {}
        for symbol, entries in snapshot.get("open_trades", {}).items():
            self._open_trades[symbol] = [
                {
                    **entry,
                    "entry_date": DateType.fromisoformat(entry["entry_date"])
                    if isinstance(entry.get("entry_date"), str)
                    else entry.get("entry_date"),
                }
                for entry in entries
            ]
        self._trade_log = [
            Trade(
                **{
                    **data,
                    "entry_date": DateType.fromisoformat(data["entry_date"])
                    if isinstance(data.get("entry_date"), str)
                    else data.get("entry_date"),
                    "exit_date": DateType.fromisoformat(data["exit_date"])
                    if isinstance(data.get("exit_date"), str)
                    else data.get("exit_date"),
                }
            )
            for data in snapshot.get("trade_log", [])
        ]
        self._applied_fill_ids = set(snapshot.get("applied_fill_ids", []))
        self._state_history = []
        for data in snapshot.get("state_history", []):
            positions = {
                symbol: Position(**position)
                for symbol, position in data.get("positions", {}).items()
            }
            self._state_history.append(
                PortfolioState(
                    timestamp=DateType.fromisoformat(data["timestamp"])
                    if isinstance(data.get("timestamp"), str)
                    else data.get("timestamp"),
                    cash=float(data["cash"]),
                    positions=positions,
                    total_value=float(data["total_value"]),
                    daily_pnl=float(data["daily_pnl"]),
                    cumulative_pnl=float(data["cumulative_pnl"]),
                    daily_return=float(data["daily_return"]),
                    previous_total=float(data["previous_total"]),
                )
            )
