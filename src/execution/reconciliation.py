"""Account reconciliation primitives shared by backtest and live adapters."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ReconciliationReport:
    """Differences between an expected checkpoint and an observed account."""

    issues: list[str] = field(default_factory=list)

    @property
    def is_consistent(self) -> bool:
        return not self.issues


def reconcile_account(
    expected: dict, observed: dict, cash_tolerance: float = 0.01
) -> ReconciliationReport:
    """Compare cash, positions and open orders using stable identifiers.

    ``order_id`` is process-local and changes across a restart.  Prefer the
    strategy-owned ``client_order_id`` and fall back to ``broker_order_id`` or
    the legacy id for old snapshots.
    """
    report = ReconciliationReport()
    expected_cash = float(expected.get("cash", 0.0))
    observed_cash = float(observed.get("cash", 0.0))
    if abs(expected_cash - observed_cash) > cash_tolerance:
        report.issues.append(
            f"cash mismatch: expected {expected_cash:.2f}, observed {observed_cash:.2f}"
        )

    expected_positions = expected.get("positions", {})
    observed_positions = observed.get("positions", {})
    symbols = set(expected_positions) | set(observed_positions)
    for symbol in sorted(symbols):
        expected_qty = int(expected_positions.get(symbol, {}).get("quantity", 0))
        observed_qty = int(observed_positions.get(symbol, {}).get("quantity", 0))
        if expected_qty != observed_qty:
            report.issues.append(
                f"position mismatch {symbol}: expected {expected_qty}, observed {observed_qty}"
            )
        expected_settled = int(expected_positions.get(symbol, {}).get("settled_quantity", 0))
        observed_settled = int(
            observed_positions.get(symbol, {}).get("settled_quantity", observed_qty)
        )
        if expected_settled != observed_settled:
            report.issues.append(
                f"settled position mismatch {symbol}: expected {expected_settled}, observed {observed_settled}"
            )

    def order_key(order: dict) -> Optional[str]:
        return order.get("client_order_id") or order.get("broker_order_id") or order.get("order_id")

    def order_map(orders: list[dict], label: str) -> dict[str, dict]:
        mapped = {}
        for order in orders:
            key = order_key(order)
            if not key:
                report.issues.append(f"{label} order has no stable identifier")
                continue
            if key in mapped:
                report.issues.append(f"duplicate {label} order identifier: {key}")
            mapped[key] = order
        return mapped

    expected_orders = order_map(expected.get("orders", []), "expected")
    observed_orders = order_map(observed.get("orders", []), "observed")
    for order_id in sorted(set(expected_orders) | set(observed_orders)):
        expected_status = expected_orders.get(order_id, {}).get("status", "MISSING")
        observed_status = observed_orders.get(order_id, {}).get("status", "MISSING")
        if expected_status != observed_status:
            report.issues.append(
                f"order mismatch {order_id}: expected {expected_status}, observed {observed_status}"
            )
    return report
