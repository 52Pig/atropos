"""BacktestEngine: main event loop orchestrator.

The engine owns the event bus, clock, broker, data source, portfolio tracker,
and strategy. Its run() method iterates over trading days, pushing market data
events and dispatching all events in priority order.
"""

import logging
import json
import hashlib
import os
from datetime import date as DateType
from typing import Any, Optional

from .event import Event, EventType, EventBus
from .clock import SimulationClock
from .context import BacktestContext
from market_data.source import DataSource
from execution.reconciliation import reconcile_account, ReconciliationReport

logger = logging.getLogger(__name__)


class BacktestEngine:
    """Event-driven backtesting engine for A-share strategies."""

    def __init__(self, config: Any = None):
        self.config = config
        self.bus = EventBus()
        self.clock: Optional[SimulationClock] = None
        self.context = BacktestContext(bus=self.bus, config=config)
        self._running = False
        self._stop_reason = ""
        # An engine owns mutable event handlers and a mutable context.  Reusing
        # it after a completed run would otherwise append handlers and corrupt
        # the event stream, so require a fresh engine per simulation.
        self._has_run = False
        self._resume_date: Optional[DateType] = None
        self._restored_strategy_state: dict = {}
        self._reconciliation_required = False
        self._loaded_run_metadata: dict = {}

    def set_data_source(self, data_source: DataSource) -> None:
        self.context.data_source = data_source
        if self.context.broker is not None:
            self.context.broker.set_data_source(data_source)

    def set_portfolio(self, portfolio) -> None:
        self.context.portfolio = portfolio
        if self.context.broker is not None:
            self.context.broker.set_portfolio(portfolio)

    def set_broker(self, broker) -> None:
        self.context.broker = broker
        broker.set_bus(self.bus)
        broker.set_portfolio(self.context.portfolio)
        if self.context.data_source:
            broker.set_data_source(self.context.data_source)

    def set_strategy(self, strategy) -> None:
        self.context.strategy = strategy
        strategy._wire(self.context)

    def set_risk_limits(self, risk_limits) -> None:
        self.context.risk_limits = risk_limits

    def _register_handlers(self) -> None:
        """Wire up all internal event handlers."""
        portfolio = self.context.portfolio
        broker = self.context.broker
        strategy = self.context.strategy

        def on_market_data(event: Event) -> None:
            bars = event.payload
            if bars is None:
                return
            bar_dict = bars if isinstance(bars, dict) else {}

            self.context.current_date = event.timestamp

            # Ex-date rights are effective before the opening auction.  Apply
            # entitlements to the previous session's settled position, and
            # cancel stale orders rather than filling them against a price
            # whose reference has already changed.
            self._apply_open_corporate_actions(event.timestamp)

            # 1. Fill orders left pending from a PRIOR day's on_bar() using TODAY's bar.
            #    This must happen BEFORE the strategy sees today's data, so that a decision
            #    made from today's close can only be filled starting tomorrow (no look-ahead).
            broker.process_pending_orders(event.timestamp, bar_dict)

            # Apply those fills before asking the strategy for today's targets.
            # Otherwise it sees stale cash/positions and can submit duplicate
            # orders on every rebalance.
            self.bus.dispatch_all_for(event.timestamp)
            if not self._running:
                return

            # 2. Strategies whose signal is available before the session can
            # evaluate now.  An after-close prediction is deliberately held
            # until SETTLEMENT below, after today's close has occurred.
            strategy_timing = (
                getattr(
                    strategy,
                    "prediction_timing_mode",
                    getattr(self.config, "prediction_timing_mode", "legacy_previous_session"),
                )
                if strategy
                else ""
            )
            if strategy and strategy_timing != "after_close":
                strategy.on_bar(event.timestamp)

            # 3. Flush ORDER_SUBMIT events so broker enqueues today's orders as pending.
            #    They are NOT filled today; they wait for tomorrow's on_market_data (step 1).
            self.bus.dispatch_all_for(event.timestamp)

        def on_signal(event: Event) -> None:
            signal = event.payload
            if signal is None:
                return

            # Rebalance: convert alpha to target weights to orders
            if hasattr(strategy, "on_signal"):
                strategy.on_signal(event.timestamp, signal)

        def on_order_submit(event: Event) -> None:
            order = event.payload
            if order is None:
                return
            broker.receive_order(order)

        def on_order_cancel(event: Event) -> None:
            if event.payload is not None:
                broker.cancel_order(str(event.payload))

        def on_order_rejected(event: Event) -> None:
            if strategy and event.payload:
                order, reason = event.payload
                strategy.on_order_rejected(order, reason)

        def on_fill(event: Event) -> None:
            fill = event.payload
            if fill is None:
                return
            applied = portfolio.apply_fill(fill)
            # Keep the context view in sync with the portfolio's canonical
            # trade ledger.  Consumers of ``context.trade_log`` (including
            # daily reports and live reconciliation adapters) must not see a
            # permanently empty list while ``get_results()`` contains trades.
            self.context.trade_log = list(portfolio.get_trade_log())
            if strategy and applied:
                strategy.on_fill(fill)

        def on_settlement(event: Event) -> None:
            # Mark to market all positions
            prices = self._get_current_prices()
            state = portfolio.mark_to_market(event.timestamp, prices)
            self.context.record_nav(event.timestamp, state.total_value)
            self.context.record_return(state.daily_return)

            # T+1 settlement
            broker.settle(event.timestamp)

            # Check risk limits
            stopped = self._check_risk_limits(state)

            if strategy and not stopped:
                strategy_timing = getattr(
                    strategy,
                    "prediction_timing_mode",
                    getattr(self.config, "prediction_timing_mode", "legacy_previous_session"),
                )
                if strategy_timing == "after_close":
                    strategy.on_bar(event.timestamp)
                # A missing after-close prediction may have emitted STOP.
                if self._running:
                    strategy.on_settle(event.timestamp)
            checkpoint_path = getattr(self.config, "checkpoint_path", None) if self.config else None
            if checkpoint_path:
                frequency = getattr(self.config, "checkpoint_every_sessions", 1)
                if len(self.context.nav_series) % frequency == 0:
                    self.save_checkpoint(checkpoint_path)

        def on_portfolio_update(event: Event) -> None:
            state = event.payload
            if state is None:
                return
            # Kept as a compatibility handler for externally emitted portfolio
            # updates.  NAV is recorded once at settlement, so this handler does
            # not perform another drawdown calculation.

        def on_stop(event: Event) -> None:
            self._stop_reason = event.payload or "Unknown stop reason"
            if broker is not None:
                broker.cancel_all_orders(self._stop_reason)
            self._running = False

        # Register all handlers
        self.bus.register(on_market_data, [EventType.MARKET_DATA])
        self.bus.register(on_signal, [EventType.SIGNAL])
        self.bus.register(on_order_submit, [EventType.ORDER_SUBMIT])
        self.bus.register(on_order_cancel, [EventType.ORDER_CANCEL])
        self.bus.register(on_order_rejected, [EventType.ORDER_REJECTED])
        self.bus.register(on_fill, [EventType.FILL])
        self.bus.register(on_settlement, [EventType.SETTLEMENT])
        self.bus.register(on_portfolio_update, [EventType.PORTFOLIO_UPDATE])
        self.bus.register(on_stop, [EventType.STOP])

    def _apply_open_corporate_actions(self, timestamp: DateType) -> None:
        """Apply ex-date actions before fills and strategy evaluation."""
        mode = getattr(self.config, "corporate_action_mode", "none") if self.config else "none"
        source = self.context.data_source
        portfolio = self.context.portfolio
        broker = self.context.broker
        if (
            mode == "none"
            or source is None
            or portfolio is None
            or not hasattr(source, "get_corporate_actions")
        ):
            return
        rights_mode = getattr(self.config, "corporate_action_rights_mode", "subscribe")
        audit = self.context.run_metadata.setdefault("corporate_actions", [])
        for action in source.get_corporate_actions(timestamp):
            if broker is not None:
                broker.cancel_symbol_orders(
                    action.symbol, "cancelled before ex-date corporate action"
                )
            if mode == "cash_only":
                if action.action_type in {"split", "bonus", "rights"} or action.share_dividend:
                    raise ValueError(
                        f"corporate_action_mode=cash_only cannot apply {action.action_type} "
                        f"for {action.symbol}; use raw prices with corporate_action_mode=full"
                    )
                if action.cash_dividend:
                    amount = portfolio.apply_cash_dividend(action)
                    audit.append(
                        {
                            "date": timestamp.isoformat(),
                            "action": action.action_type,
                            "symbol": action.symbol,
                            "cash_dividend": amount,
                        }
                    )
            else:
                audit.append(
                    {
                        "date": timestamp.isoformat(),
                        "action": action.action_type,
                        **portfolio.apply_corporate_action(action, rights_mode=rights_mode),
                    }
                )

    def _get_current_prices(self) -> dict[str, float]:
        """Get current close prices for all positions and universe."""
        prices = {}
        if self.context.data_source is None:
            return prices
        date = self.context.current_date or DateType.today()
        # Prices for positions
        for sym, pos in self.context.portfolio.positions().items():
            price = self.context.data_source.get_close_price(sym, date)
            if price is not None:
                prices[sym] = price
        return prices

    def _check_risk_limits(self, state) -> bool:
        """Check risk limits and push STOP if breached."""
        violations = []
        if self.context.risk_limits is not None:
            limits = self.context.risk_limits
            if hasattr(limits, "check"):
                violations.extend(limits.check(state, self.context))

        max_dd = getattr(self.config, "max_drawdown_stop", 0.0) if self.config else 0.0
        if max_dd > 0:
            history = self.context.portfolio.history() if self.context.portfolio else []
            peak = max((s.total_value for s in history), default=state.total_value)
            dd = (peak - state.total_value) / peak if peak > 0 else 0.0
            if dd >= max_dd:
                violations.append(f"Max drawdown {dd:.2%} >= limit {max_dd:.2%}")

        if violations:
            reason = "; ".join(dict.fromkeys(violations))
            if self.context.broker is not None:
                self.context.broker.cancel_all_orders(reason)
            self.bus.push_new(EventType.STOP, state.timestamp, reason)
            return True
        return False

    def run(
        self,
        start: Optional[DateType] = None,
        end: Optional[DateType] = None,
    ) -> BacktestContext:
        """Execute the backtest.

        Args:
            start: start date (overrides config)
            end: end date (overrides config)

        Returns:
            BacktestContext with results (NAV series, trade log, metrics).
        """
        # Resolve date range
        if start is None and self.config:
            start = self.config.start_date
        if end is None and self.config:
            end = self.config.end_date

        if start is None or end is None:
            raise ValueError("start_date and end_date must be provided via config or directly")
        if self._has_run:
            raise RuntimeError(
                "BacktestEngine instances are single-run; create a new engine "
                "with a fresh portfolio for another simulation"
            )
        if self._reconciliation_required:
            raise RuntimeError("checkpoint requires account reconciliation before resume")
        self._has_run = True

        # Persist the reproducibility inputs alongside results.  This is
        # deliberately metadata only; the data source remains responsible for
        # its own cache and storage lifecycle.
        config_dict = (
            self.config.to_dict()
            if self.config is not None and hasattr(self.config, "to_dict")
            else {}
        )
        config_json = json.dumps(config_dict, sort_keys=True, default=str)
        source_root = getattr(self.context.data_source, "data_root", None)
        if source_root is None:
            source_root = getattr(self.context.data_source, "_root", None)
        self.context.run_metadata = {
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "config_sha256": self.config.fingerprint()
            if self.config is not None and hasattr(self.config, "fingerprint")
            else hashlib.sha256(config_json.encode("utf-8")).hexdigest(),
            "config": config_dict,
            "data_source": type(self.context.data_source).__name__
            if self.context.data_source
            else None,
            "data_root": str(source_root) if source_root is not None else None,
        }
        if self.context.data_source is not None and hasattr(
            self.context.data_source, "get_metadata_coverage"
        ):
            self.context.run_metadata["metadata_coverage"] = (
                self.context.data_source.get_metadata_coverage()
            )
        if self.context.data_source is not None and hasattr(
            self.context.data_source, "get_price_adjustment_metadata"
        ):
            self.context.run_metadata["price_adjustment"] = (
                self.context.data_source.get_price_adjustment_metadata()
            )
        validation_report = (
            getattr(self.config, "_data_validation_report", None)
            if self.config is not None
            else None
        )
        if validation_report is not None:
            self.context.run_metadata["data_validation"] = dict(validation_report)
        if strategy := self.context.strategy:
            prediction_source = getattr(strategy, "prediction_source", None)
            if prediction_source is not None and hasattr(prediction_source, "stats"):
                self.context.run_metadata["prediction_audit"] = prediction_source.stats()
        if self._loaded_run_metadata:
            self.context.run_metadata["resumed_from_run_metadata"] = self._loaded_run_metadata

        strategy = self.context.strategy

        # Initialize clock
        observed_days = []
        if self.context.data_source is not None and hasattr(
            self.context.data_source, "get_trading_days"
        ):
            observed_days = self.context.data_source.get_trading_days(start, end)
        self.clock = SimulationClock(start, end, trading_days=observed_days)
        self.context.clock = self.clock
        if strategy:
            # set_strategy may have happened before the clock existed.
            strategy._wire(self.context)

        # Register event handlers
        self._register_handlers()

        # Initialize strategy
        if strategy:
            strategy.on_init()
            strategy.on_start()
            if self._restored_strategy_state:
                strategy.restore(self._restored_strategy_state)

        self._running = True

        # --- MAIN LOOP ---
        for trading_date in self.clock:
            if not self._running:
                break
            if self._resume_date is not None and trading_date <= self._resume_date:
                continue

            self.context.previous_date = self.context.current_date
            self.context.current_date = trading_date

            # Push MARKET_DATA for the full universe unless the strategy
            # explicitly provides a narrower, semantically complete scope.
            # Target-weight strategies only need current targets, held symbols,
            # and pending-order symbols. This avoids constructing thousands of
            # unused Bar objects while preserving the same fill and settlement
            # order for the symbols that can affect the portfolio.
            configured_universe = getattr(self.config, "universe", None) if self.config else None
            scoped_symbols = (
                strategy.required_market_symbols(trading_date) if strategy is not None else None
            )
            if scoped_symbols is not None:
                universe = [
                    symbol
                    for symbol in sorted(set(scoped_symbols))
                    if self.context.data_source.has_data(symbol, trading_date)
                ]
            elif configured_universe is None:
                universe = self.context.data_source.get_universe(trading_date)
            else:
                universe = [
                    symbol
                    for symbol in configured_universe
                    if self.context.data_source.has_data(symbol, trading_date)
                ]
            bars = self.context.data_source.get_bars(universe, trading_date, trading_date)
            bar_dict = {}
            for sym, bar_list in bars.items():
                if bar_list:
                    bar_dict[sym] = bar_list[0]

            self.bus.push_new(EventType.MARKET_DATA, trading_date, bar_dict)

            # Dispatch all events for this timestamp
            self.bus.dispatch_all_for(trading_date)

            # End-of-day settlement
            self.bus.push_new(EventType.SETTLEMENT, trading_date)
            self.bus.dispatch_all_for(trading_date)

        # --- FINISH ---
        if strategy:
            strategy.on_end()

        self.context.stop_reason = self._stop_reason or "End of date range"
        return self.context

    def save_checkpoint(self, path: str) -> None:
        """Atomically persist engine, portfolio, broker, and strategy state."""
        if self.context.portfolio is None or self.context.broker is None:
            raise RuntimeError("portfolio and broker must be configured before checkpointing")
        payload = {
            "version": 1,
            "last_date": self.context.current_date.isoformat()
            if self.context.current_date
            else None,
            "run_metadata": self.context.run_metadata,
            "portfolio": self.context.portfolio.snapshot(),
            "broker": self.context.broker.snapshot(),
            "strategy": self.context.strategy.snapshot() if self.context.strategy else {},
            "nav_series": [(d.isoformat(), value) for d, value in self.context.nav_series],
            "daily_returns": list(self.context.daily_returns),
        }
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        temp_path = f"{path}.tmp"
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
        os.replace(temp_path, path)

    def load_checkpoint(self, path: str) -> None:
        """Load a checkpoint before :meth:`run`; reject mismatched configs."""
        if self._has_run:
            raise RuntimeError("cannot load a checkpoint after the engine has run")
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("version") != 1:
            raise ValueError("unsupported checkpoint version")
        config_dict = (
            self.config.to_dict()
            if self.config is not None and hasattr(self.config, "to_dict")
            else {}
        )
        config_json = json.dumps(config_dict, sort_keys=True, default=str)
        expected = (
            self.config.fingerprint()
            if self.config is not None and hasattr(self.config, "fingerprint")
            else hashlib.sha256(config_json.encode("utf-8")).hexdigest()
        )
        actual = payload.get("run_metadata", {}).get("config_sha256")
        if actual and actual != expected:
            raise ValueError(
                "checkpoint configuration fingerprint does not match current configuration"
            )
        if self.context.portfolio is None or self.context.broker is None:
            raise RuntimeError("configure portfolio and broker before loading a checkpoint")
        self.context.portfolio.restore(payload.get("portfolio", {}))
        self.context.broker.restore(payload.get("broker", {}))
        self.context.nav_series = [
            (DateType.fromisoformat(d), float(value)) for d, value in payload.get("nav_series", [])
        ]
        self.context.daily_returns = [float(value) for value in payload.get("daily_returns", [])]
        self._loaded_run_metadata = dict(payload.get("run_metadata", {}))
        last_date = payload.get("last_date")
        self._resume_date = DateType.fromisoformat(last_date) if last_date else None
        self._restored_strategy_state = payload.get("strategy", {})
        self._checkpoint_expected_account = {
            **self.context.portfolio.reconciliation_snapshot(),
            **self.context.broker.reconciliation_snapshot(),
        }
        self._reconciliation_required = True

    def reconcile_checkpoint(self, observed_account: dict) -> ReconciliationReport:
        """Validate live account state before allowing a checkpoint resume."""
        expected = getattr(self, "_checkpoint_expected_account", {})
        report = reconcile_account(expected, observed_account)
        if report.is_consistent:
            self._reconciliation_required = False
        return report

    def get_results(self) -> dict:
        """Return a results dictionary for analysis and reporting."""

        history = self.context.portfolio.history() if self.context.portfolio else []
        return {
            "nav_series": self.context.nav_series,
            "daily_returns": self.context.daily_returns,
            "trade_log": self.context.portfolio.get_trade_log() if self.context.portfolio else [],
            "history": history,
            "stop_reason": self.context.stop_reason,
            "run_metadata": self.context.run_metadata,
        }
