from datetime import date
import json

from backtest.config import BacktestConfig
from market_data.prediction_source import PredictionDataSource
from market_data.schema import Bar
from market_data.csv_source import CsvDataSource
from market_data.validator import DataValidator
from engine.loop import BacktestEngine
from execution.broker import SimulatedBroker
from execution.fill import NextBarOpenFill
from execution.market_rules import price_limit_ratio
from execution.order import Order, OrderSide, OrderStatus, OrderManager
from portfolio.state import PortfolioTracker, Position
from market_data.schema import CorporateAction
from engine.strategy import Strategy
from backtest.application.performance import summary_statistics
from portfolio.state import Trade


class _NoOpStrategy(Strategy):
    pass


def test_config_round_trip_preserves_strategy_block():
    config = BacktestConfig.from_dict(
        {
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
            "strategy": {"type": "ModelBasedStrategy", "top_k": 7},
        }
    )
    assert config.strategy_config == {"type": "ModelBasedStrategy", "top_k": 7}
    assert config.to_dict()["strategy"]["top_k"] == 7


def test_config_round_trip_preserves_name_without_changing_simulation_fingerprint():
    config = BacktestConfig.from_dict(
        {
            "name": "morning-run",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
        }
    )
    equivalent = BacktestConfig.from_dict(
        {
            "name": "evening-run",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
        }
    )

    assert config.name == "morning-run"
    assert config.to_dict()["name"] == "morning-run"
    assert config.fingerprint() == equivalent.fingerprint()


def test_json_config_resolves_relative_paths_from_config_directory(tmp_path):
    config_path = tmp_path / "config" / "run.json"
    config_path.parent.mkdir()
    config_path.write_text(
        json.dumps(
            {
                "start_date": "2024-01-01",
                "end_date": "2024-01-02",
                "data_root": "../data",
                "predictions_csv": "predictions.csv",
                "output_dir": "../results/run",
            }
        ),
        encoding="utf-8",
    )

    config = BacktestConfig.from_json(str(config_path))

    assert config.data_root == str((tmp_path / "data").resolve())
    assert config.predictions_csv == str((config_path.parent / "predictions.csv").resolve())
    assert config.output_dir == str((tmp_path / "results" / "run").resolve())


def test_default_backtest_output_uses_ignored_output_tree():
    assert BacktestConfig().output_dir == "./output/end_to_end_backtests"


def test_market_data_directory_must_be_configured_explicitly():
    config = BacktestConfig(
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 2),
    )

    assert any("data_root must point to an external" in error for error in config.validate())


def test_json_config_keeps_absolute_paths(tmp_path):
    config_path = tmp_path / "run.json"
    config_path.write_text(
        json.dumps(
            {
                "start_date": "2024-01-01",
                "end_date": "2024-01-02",
                "data_root": "D:/market-data",
            }
        ),
        encoding="utf-8",
    )

    config = BacktestConfig.from_json(str(config_path))

    assert config.data_root == "D:/market-data"


def test_config_rejects_double_counted_corporate_actions():
    config = BacktestConfig(
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 2),
        price_adjustment="adjusted",
        corporate_action_mode="full",
    )
    assert any("double-counted" in error for error in config.validate())


def test_config_fingerprint_ignores_runtime_output_and_resume_fields():
    config = BacktestConfig(start_date=date(2024, 1, 1), end_date=date(2024, 1, 2))
    first = config.fingerprint()
    config.output_dir = "other"
    config.resume_checkpoint_path = "checkpoint.json"
    assert config.fingerprint() == first


def test_order_manager_snapshot_round_trip():
    manager = OrderManager()
    order = manager.submit("000001", OrderSide.BUY, 100, timestamp=date(2024, 1, 2))
    order.fill(100, 10.5)
    snapshot = manager.snapshot()
    restored = OrderManager()
    restored.restore(snapshot)
    recovered = restored.get(order.order_id)
    assert recovered is not None
    assert recovered.status == OrderStatus.FILLED
    assert recovered.avg_fill_price == 10.5


def test_order_client_id_is_idempotent_across_broker_retries():
    broker = SimulatedBroker()
    first = Order(
        "internal-1",
        "000001",
        OrderSide.BUY,
        100,
        timestamp=date(2024, 1, 2),
        client_order_id="strategy-20240102-000001",
    )
    retry = Order(
        "internal-retry",
        "000001",
        OrderSide.BUY,
        100,
        timestamp=date(2024, 1, 2),
        client_order_id="strategy-20240102-000001",
    )
    assert broker.receive_order(first) is None
    assert broker.receive_order(retry) is None
    assert len(broker.pending_orders) == 1
    assert broker.pending_orders[0] is first


def test_rejected_client_order_retry_returns_original_reason():
    portfolio = PortfolioTracker(100_000)
    broker = SimulatedBroker()
    broker.set_portfolio(portfolio)
    first = Order(
        "bad-1",
        "000001",
        OrderSide.BUY,
        101,
        timestamp=date(2024, 1, 2),
        client_order_id="stable-reject",
    )
    reason = broker.receive_order(first)
    assert reason is not None
    retry = Order(
        "bad-retry",
        "000001",
        OrderSide.BUY,
        101,
        timestamp=date(2024, 1, 2),
        client_order_id="stable-reject",
    )
    assert broker.receive_order(retry) == reason
    assert len(broker.pending_orders) == 0


def test_order_manager_register_advances_generated_id_counter():
    manager = OrderManager()
    external = Order("ORD00000042", "000001", OrderSide.BUY, 100)
    manager.register(external)
    generated = manager.submit("000002", OrderSide.BUY, 100)
    assert generated.order_id == "ORD00000043"


def test_portfolio_and_broker_snapshot_round_trip():
    portfolio = PortfolioTracker(100_000)
    portfolio.positions()["000001"] = Position(
        "000001", quantity=100, settled_quantity=100, avg_cost=10, last_price=11
    )
    portfolio.cash = 98_000
    portfolio._trade_log.append(
        Trade(
            "000001",
            date(2024, 1, 1),
            date(2024, 1, 2),
            9,
            10,
            100,
            100,
            95,
            0.1,
            1,
        )
    )
    portfolio.mark_to_market(date(2024, 1, 2), {"000001": 11})
    restored_portfolio = PortfolioTracker(1)
    restored_portfolio.restore(portfolio.snapshot())
    assert restored_portfolio.cash == 98_000
    assert restored_portfolio.get_position("000001").last_price == 11
    assert len(restored_portfolio.get_trade_log()) == 1
    assert len(restored_portfolio.history()) == 1

    broker = SimulatedBroker()
    order = Order("pending", "000001", OrderSide.BUY, 100, timestamp=date(2024, 1, 2))
    broker.pending_orders.append(order)
    broker._last_close["000001"] = 10.0
    restored_broker = SimulatedBroker()
    restored_broker.restore(broker.snapshot())
    assert restored_broker.pending_orders[0].order_id == "pending"
    assert restored_broker.pending_orders[0] is restored_broker.order_manager.get("pending")
    assert restored_broker._last_close["000001"] == 10.0


def test_portfolio_ignores_duplicate_fill_event():
    from execution.fill import Fill

    portfolio = PortfolioTracker(10_000)
    fill = Fill(
        order_id="o1",
        client_order_id="c1",
        fill_id="f1",
        symbol="000001",
        side=OrderSide.BUY,
        quantity=100,
        price=10,
        commission=1,
        stamp_tax=0,
        transfer_fee=0,
        timestamp=date(2024, 1, 2),
        remaining_quantity=0,
    )
    assert portfolio.apply_fill(fill) is True
    cash_after_first = portfolio.cash
    assert portfolio.apply_fill(fill) is False
    assert portfolio.cash == cash_after_first
    restored = PortfolioTracker(1)
    restored.restore(portfolio.snapshot())
    assert restored.apply_fill(fill) is False


def test_engine_checkpoint_round_trip(tmp_path):
    config = BacktestConfig(start_date=date(2024, 1, 1), end_date=date(2024, 1, 2))
    portfolio = PortfolioTracker(10_000)
    broker = SimulatedBroker()
    engine = BacktestEngine(config)
    engine.set_portfolio(portfolio)
    engine.set_broker(broker)
    engine.context.current_date = date(2024, 1, 1)
    engine.context.nav_series = [(date(2024, 1, 1), 10_100)]
    engine.context.daily_returns = [0.01]
    engine.context.run_metadata = {"config_sha256": config.fingerprint()}
    path = tmp_path / "checkpoint.json"
    engine.save_checkpoint(str(path))

    resumed_config = BacktestConfig(start_date=date(2024, 1, 1), end_date=date(2024, 1, 2))
    resumed_config.resume_checkpoint_path = str(path)
    restored = BacktestEngine(resumed_config)
    restored.set_portfolio(PortfolioTracker(1))
    restored.set_broker(SimulatedBroker())
    restored.load_checkpoint(str(path))
    assert restored._resume_date == date(2024, 1, 1)
    assert restored.context.nav_series == [(date(2024, 1, 1), 10_100.0)]
    report = restored.reconcile_checkpoint({"cash": 10_000, "positions": {}, "orders": []})
    assert report.is_consistent


def test_reconciliation_reports_position_mismatch():
    from execution.reconciliation import reconcile_account

    report = reconcile_account(
        {"cash": 100, "positions": {"000001": {"quantity": 100}}, "orders": []},
        {"cash": 100, "positions": {"000001": {"quantity": 0}}, "orders": []},
    )
    assert not report.is_consistent
    assert "position mismatch" in report.issues[0]


def test_reconciliation_prefers_client_order_id_across_restart():
    from execution.reconciliation import reconcile_account

    report = reconcile_account(
        {
            "cash": 100,
            "positions": {},
            "orders": [
                {"order_id": "ORD00000001", "client_order_id": "stable-1", "status": "PENDING"},
            ],
        },
        {
            "cash": 100,
            "positions": {},
            "orders": [
                {"order_id": "BROKER-77", "client_order_id": "stable-1", "status": "PENDING"},
            ],
        },
    )
    assert report.is_consistent


def test_validator_merge_keeps_errors():
    bars = {
        "000001": [
            Bar("000001", date(2024, 1, 2), 10, 9, 10, 10, -1, 1000),
        ],
    }
    report = DataValidator().validate_all(bars)
    assert not report.is_valid
    assert any("negative volume" in error for error in report.errors)


def test_validator_allows_one_tick_ohlc_rounding_but_rejects_large_gap():
    near = Bar("000001", date(2024, 1, 2), 10.00, 10.00, 10.00, 9.99, 100, 1000)
    report = DataValidator().validate_symbol("000001", [near])
    assert report.is_valid
    assert any("rounding tolerance" in warning for warning in report.warnings)

    bad = Bar("000001", date(2024, 1, 2), 10.00, 9.00, 8.00, 10.00, 100, 1000)
    assert not DataValidator().validate_symbol("000001", [bad]).is_valid


def test_validator_skips_limit_check_on_adjustment_boundary():
    bars = [
        Bar("000001", date(2024, 1, 2), 10, 10, 10, 10, 100, 1000, 1.0),
        Bar("000001", date(2024, 1, 3), 20, 20, 20, 20, 100, 2000, 2.0),
    ]
    report = DataValidator().validate_symbol("000001", bars)
    assert not any(
        "exceeds limit" in warning or "below limit" in warning for warning in report.warnings
    )


def test_validator_uses_cumulative_limit_after_missing_sessions():
    bars = [
        Bar("000001", date(2024, 1, 2), 10, 10, 10, 10, 100, 1000),
        Bar("000001", date(2024, 1, 5), 12.5, 12.5, 12.5, 12.5, 100, 1250),
    ]
    report = DataValidator().validate_symbol(
        "000001",
        bars,
        trading_days=[date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5)],
    )
    assert not any("exceeds limit" in warning for warning in report.warnings)
    assert any("spans" in warning for warning in report.warnings)


def test_summary_statistics_uses_initial_value_and_reports_turnover():
    trade = Trade("000001", date(2024, 1, 2), date(2024, 1, 3), 10, 11, 100, 100, 95, 0.1, 1)
    stats = summary_statistics([0.1], [11_000], [trade], initial_value=10_000)
    assert abs(stats["total_return"] - 0.1) < 1e-12
    assert stats["turnover_rate"] > 0


def test_portfolio_applies_split_and_cash_dividend():
    portfolio = PortfolioTracker(1_000)
    portfolio.positions()["000001"] = Position(
        "000001", quantity=100, settled_quantity=100, avg_cost=10
    )
    portfolio.apply_corporate_action(
        CorporateAction("000001", date(2024, 1, 3), "split", split_ratio=2)
    )
    assert portfolio.get_position("000001").quantity == 200
    assert portfolio.get_position("000001").avg_cost == 5
    portfolio.apply_corporate_action(
        CorporateAction("000001", date(2024, 1, 4), "dividend", cash_dividend=0.5)
    )
    assert portfolio.cash == 1_100


def test_corporate_action_uses_settled_entitlement_and_validates_rights():
    portfolio = PortfolioTracker(10_000)
    portfolio.positions()["000001"] = Position(
        "000001", quantity=100, settled_quantity=50, avg_cost=10
    )
    result = portfolio.apply_corporate_action(
        CorporateAction("000001", date(2024, 1, 3), "dividend", cash_dividend=1.0)
    )
    assert result["eligible_quantity"] == 50
    assert portfolio.cash == 10_050

    rights = CorporateAction(
        "000001", date(2024, 1, 4), "rights", rights_price=2.0, rights_ratio=0.5
    )
    result = portfolio.apply_corporate_action(rights)
    assert result["rights_quantity"] == 25
    assert portfolio.get_position("000001").quantity == 125
    assert portfolio.cash == 10_000


def test_rights_mode_reject_is_atomic_and_explicit():
    portfolio = PortfolioTracker(100)
    portfolio.positions()["000001"] = Position(
        "000001", quantity=100, settled_quantity=100, avg_cost=10
    )
    action = CorporateAction(
        "000001",
        date(2024, 1, 4),
        "rights",
        cash_dividend=0.5,
        rights_price=2.0,
        rights_ratio=0.5,
    )
    try:
        portfolio.apply_corporate_action(action, rights_mode="reject")
    except ValueError as exc:
        assert "corporate_action_rights_mode=reject" in str(exc)
    else:
        raise AssertionError("reject mode must not silently omit a rights issue")
    assert portfolio.cash == 100
    assert portfolio.get_position("000001").quantity == 100


def test_rights_insufficient_cash_is_atomic():
    portfolio = PortfolioTracker(1)
    portfolio.positions()["000001"] = Position(
        "000001", quantity=100, settled_quantity=100, avg_cost=10
    )
    action = CorporateAction(
        "000001",
        date(2024, 1, 4),
        "rights",
        cash_dividend=0.5,
        rights_price=2.0,
        rights_ratio=0.5,
    )
    try:
        portfolio.apply_corporate_action(action)
    except ValueError as exc:
        assert "Insufficient cash" in str(exc)
    else:
        raise AssertionError("underfunded rights issue must fail")
    assert portfolio.cash == 1
    assert portfolio.get_position("000001").quantity == 100


def test_engine_applies_ex_date_action_before_pending_orders():
    from engine.loop import BacktestEngine

    class _ActionSource:
        def get_corporate_actions(self, d):
            return [CorporateAction("000001", d, "dividend", cash_dividend=1.0)]

    config = BacktestConfig(
        start_date=date(2024, 1, 3),
        end_date=date(2024, 1, 3),
        corporate_action_mode="full",
    )
    portfolio = PortfolioTracker(1_000)
    portfolio.positions()["000001"] = Position(
        "000001", quantity=100, settled_quantity=100, avg_cost=10
    )
    broker = SimulatedBroker()
    pending = Order("pending", "000001", OrderSide.BUY, 100, timestamp=date(2024, 1, 2))
    broker.pending_orders.append(pending)
    engine = BacktestEngine(config)
    engine.set_data_source(_ActionSource())
    engine.set_portfolio(portfolio)
    engine.set_broker(broker)
    engine.context.run_metadata = {}

    engine._apply_open_corporate_actions(date(2024, 1, 3))
    assert portfolio.cash == 1_100
    assert pending.status == OrderStatus.CANCELLED
    assert engine.context.run_metadata["corporate_actions"][0]["cash_dividend"] == 100


def test_engine_passes_rights_mode_to_portfolio():
    from engine.loop import BacktestEngine

    class _ActionSource:
        def get_corporate_actions(self, d):
            return [
                CorporateAction(
                    "000001",
                    d,
                    "rights",
                    rights_price=2.0,
                    rights_ratio=0.5,
                )
            ]

    config = BacktestConfig(
        start_date=date(2024, 1, 3),
        end_date=date(2024, 1, 3),
        corporate_action_mode="full",
        corporate_action_rights_mode="reject",
    )
    portfolio = PortfolioTracker(1_000)
    portfolio.positions()["000001"] = Position(
        "000001", quantity=100, settled_quantity=100, avg_cost=10
    )
    engine = BacktestEngine(config)
    engine.set_data_source(_ActionSource())
    engine.set_portfolio(portfolio)
    engine.set_broker(SimulatedBroker())
    engine.context.run_metadata = {}

    try:
        engine._apply_open_corporate_actions(date(2024, 1, 3))
    except ValueError as exc:
        assert "corporate_action_rights_mode=reject" in str(exc)
    else:
        raise AssertionError("engine must enforce configured rights mode")
    assert portfolio.cash == 1_000
    assert portfolio.get_position("000001").quantity == 100


def test_csv_source_filters_point_in_time_suspension_and_st(tmp_path):

    bars = tmp_path / "bars"
    bars.mkdir()
    (bars / "000001.csv").write_text(
        "date,open,high,low,close,volume,amount\n"
        "2024-01-02,10,10,10,10,100,1000\n"
        "2024-01-03,10,10,10,10,100,1000\n"
        "2024-01-04,10,10,10,10,100,1000\n",
        encoding="utf-8",
    )
    meta = tmp_path / "metadata.csv"
    meta.write_text(
        "symbol,date,effective_to,is_st,is_suspended,listing_date,delisting_date\n"
        "000001,2024-01-01,2024-01-02,0,0,2024-01-01,2024-12-31\n"
        "000001,2024-01-03,2024-01-03,0,1,2024-01-01,2024-12-31\n"
        "000001,2024-01-04,,1,0,2024-01-01,2024-12-31\n",
        encoding="utf-8",
    )
    from market_data.csv_source import CsvDataSource

    source = CsvDataSource(str(bars), sector_data_path=str(meta), exclude_st=True)
    assert source.get_universe(date(2024, 1, 2)) == ["000001"]
    assert source.get_universe(date(2024, 1, 3)) == []
    assert source.get_universe(date(2024, 1, 4)) == []
    assert source.get_is_suspended("000001", date(2024, 1, 3))
    assert source.get_metadata_coverage()["coverage_by_field"]["is_suspended"] == 1


def test_prediction_timing_contract_rejects_future_rows(tmp_path):
    path = tmp_path / "predictions.csv"
    path.write_text(
        "stock_code,date,composite_score,feature_cutoff_date,prediction_available_date,"
        "earliest_fill_date,feature_cutoff_timestamp,prediction_timestamp,earliest_fill_timestamp,timing_contract\n"
        "000001.SZ,20240102,10,20240102,20240102,20240103,"
        "2024-01-02T15:00:00,2024-01-02T15:05:00,2024-01-03T09:30:00,after_close_next_open\n"
        "000001.SZ,20240103,20,20240103,20240103,20240104,"
        "2024-01-03T15:00:00,2024-01-03T15:05:00,2024-01-04T09:30:00,after_close_next_open\n",
        encoding="utf-8",
    )
    source = PredictionDataSource(str(path), timing_mode="after_close").load()
    assert source.available_prediction_dates(date(2024, 1, 2), mode="after_close") == [
        date(2024, 1, 2)
    ]
    metadata = source.get_timing_metadata("000001.SZ", date(2024, 1, 2))
    assert metadata["earliest_fill_date"] == date(2024, 1, 3)
    assert metadata["prediction_timestamp"].hour == 15


def test_nonlegacy_prediction_mode_requires_explicit_timing_schema(tmp_path):
    path = tmp_path / "legacy_predictions.csv"
    path.write_text(
        "stock_code,date,composite_score\n000001.SZ,20240102,10\n",
        encoding="utf-8",
    )
    from pytest import raises

    with raises(ValueError, match="lacks timing columns"):
        PredictionDataSource(str(path), timing_mode="after_close").load()


def test_assumed_prediction_timing_requires_explicit_opt_in(tmp_path):
    path = tmp_path / "assumed_predictions.csv"
    path.write_text(
        "stock_code,date,composite_score,feature_cutoff_date,prediction_available_date,"
        "earliest_fill_date,feature_cutoff_timestamp,prediction_timestamp,earliest_fill_timestamp,timing_contract\n"
        "000001.SZ,20240102,10,20240102,20240102,20240103,"
        "2024-01-02T15:00:00,2024-01-02T15:05:00,2024-01-03T09:30:00,"
        "after_close_next_open_assumed_from_legacy_export\n",
        encoding="utf-8",
    )
    from pytest import raises

    with raises(ValueError, match="assumed_from_legacy"):
        PredictionDataSource(str(path), timing_mode="after_close").load()
    source = PredictionDataSource(
        str(path), timing_mode="after_close", allow_timing_assumptions=True
    ).load()
    assert source.stats()["timing_rows_assumed"] == 1


def test_prediction_source_rejects_duplicate_symbol_date_rows(tmp_path):
    path = tmp_path / "duplicate_predictions.csv"
    path.write_text(
        "stock_code,date,composite_score\n000001.SZ,20240102,10\n000001.SZ,20240102,11\n",
        encoding="utf-8",
    )
    from pytest import raises

    with raises(ValueError, match="duplicate symbol/date"):
        PredictionDataSource(str(path), encoding="utf-8").load()


def test_after_close_strategy_consumes_current_session_prediction(tmp_path):
    path = tmp_path / "timed_predictions.csv"
    path.write_text(
        "stock_code,date,composite_score,feature_cutoff_date,prediction_available_date,"
        "earliest_fill_date,feature_cutoff_timestamp,prediction_timestamp,"
        "earliest_fill_timestamp,timing_contract\n"
        "000001.SZ,20240102,10,20240102,20240102,20240103,"
        "2024-01-02T15:00:00,2024-01-02T15:05:00,2024-01-03T09:30:00,"
        "after_close_next_open\n",
        encoding="utf-8",
    )
    source = PredictionDataSource(str(path), timing_mode="after_close").load()
    from backtest.application.model_strategy import ModelBasedStrategy

    strategy = ModelBasedStrategy(source, prediction_timing_mode="after_close")
    assert strategy._get_prediction_date(date(2024, 1, 2)) == date(2024, 1, 2)
    assert strategy._get_prediction_date(date(2024, 1, 3)) is None


def test_missing_prediction_policy_halt_emits_stop(tmp_path):
    path = tmp_path / "predictions.csv"
    path.write_text("stock_code,date,composite_score\n000001.SZ,20240102,10\n", encoding="utf-8")
    source = PredictionDataSource(str(path), encoding="utf-8").load()
    from backtest.application.model_strategy import ModelBasedStrategy
    from engine.event import EventBus, EventType

    strategy = ModelBasedStrategy(source, missing_prediction_policy="halt")
    strategy._bus = EventBus()
    strategy._handle_missing_predictions(date(2024, 1, 3), date(2024, 1, 3), "missing")
    event = strategy._bus.pop()
    assert event is not None and event.type == EventType.STOP


def test_after_close_prediction_is_submitted_at_close_and_fills_next_session(tmp_path):
    bars = tmp_path / "bars"
    bars.mkdir()
    (bars / "000001.csv").write_text(
        "date,open,high,low,close,volume,amount\n"
        "2024-01-03,10,10.2,9.9,10,100000,1000000\n"
        "2024-01-04,10.1,10.3,10,10.2,100000,1020000\n"
        "2024-01-05,10.2,10.4,10.1,10.3,100000,1030000\n",
        encoding="utf-8",
    )
    predictions = tmp_path / "timed.csv"
    predictions.write_text(
        "stock_code,date,composite_score,feature_cutoff_date,prediction_available_date,"
        "earliest_fill_date,feature_cutoff_timestamp,prediction_timestamp,"
        "earliest_fill_timestamp,timing_contract\n"
        "000001,20240103,100,20240103,20240103,20240104,"
        "2024-01-03T15:00:00,2024-01-03T15:05:00,2024-01-04T09:30:00,"
        "after_close_next_open\n"
        "000001,20240104,100,20240104,20240104,20240105,"
        "2024-01-04T15:00:00,2024-01-04T15:05:00,2024-01-05T09:30:00,"
        "after_close_next_open\n",
        encoding="utf-8",
    )
    config = BacktestConfig(
        start_date=date(2024, 1, 3),
        end_date=date(2024, 1, 5),
        initial_cash=100_000,
        data_root=str(bars),
        universe=["000001"],
        prediction_timing_mode="after_close",
        predictions_csv=str(predictions),
        strategy_config={"type": "ModelBasedStrategy", "top_k": 1, "min_score": 0},
        generate_report=False,
        generate_plots=False,
    )
    from backtest.run import run_backtest

    result = run_backtest(config)
    orders = result["context"].broker.order_manager.all_orders()
    assert orders
    assert orders[0].signal_timestamp.isoformat() == "2024-01-03T15:05:00"
    assert orders[0].submit_timestamp.isoformat() == "2024-01-03T15:05:00"
    assert orders[0].earliest_fill_date == date(2024, 1, 4)
    assert orders[0].execution_timestamp.date() == date(2024, 1, 4)


def test_order_rejects_nonmonotonic_timestamps():
    from datetime import datetime
    from pytest import raises

    with raises(ValueError, match="submit_timestamp"):
        Order(
            "bad-time",
            "000001",
            OrderSide.BUY,
            100,
            signal_timestamp=datetime(2024, 1, 2, 15, 5),
            submit_timestamp=datetime(2024, 1, 2, 15, 4),
        )


def test_order_timing_fields_round_trip():
    from datetime import datetime

    manager = OrderManager()
    order = manager.submit(
        "000001",
        OrderSide.BUY,
        100,
        timestamp=date(2024, 1, 2),
        signal_timestamp=datetime(2024, 1, 2, 15),
        submit_timestamp=datetime(2024, 1, 2, 15, 1),
        earliest_fill_date=date(2024, 1, 3),
        earliest_fill_timestamp=datetime(2024, 1, 3, 9, 30),
        prediction_date=date(2024, 1, 2),
        feature_cutoff_date=date(2024, 1, 2),
        prediction_timestamp=datetime(2024, 1, 2, 15, 5),
        feature_cutoff_timestamp=datetime(2024, 1, 2, 15),
    )
    restored = Order.from_dict(order.to_dict())
    assert restored.earliest_fill_date == date(2024, 1, 3)
    assert restored.earliest_fill_timestamp.hour == 9
    assert restored.prediction_timestamp.minute == 5


def test_csv_source_loads_point_in_time_metadata_and_actions(tmp_path):

    bars = tmp_path / "bars"
    bars.mkdir()
    (bars / "000001.csv").write_text(
        "date,open,high,low,close,volume,amount\n2024-01-02,10,10,10,10,100,1000\n",
        encoding="utf-8",
    )
    meta = tmp_path / "metadata.csv"
    meta.write_text(
        "symbol,date,listing_date,delisting_date,is_st\n000001,2024-01-01,2024-01-01,2024-12-31,0\n",
        encoding="utf-8",
    )
    actions = tmp_path / "actions.csv"
    actions.write_text(
        "symbol,ex_date,action_type,cash_dividend\n000001,2024-01-02,dividend,0.5\n",
        encoding="utf-8",
    )
    from market_data.csv_source import CsvDataSource

    source = CsvDataSource(
        str(bars), sector_data_path=str(meta), corporate_actions_path=str(actions)
    )
    assert source.get_universe(date(2024, 1, 2)) == ["000001"]
    assert source.get_universe(date(2025, 1, 2)) == []
    assert source.get_corporate_actions(date(2024, 1, 2))[0].cash_dividend == 0.5


def test_csv_source_applies_explicit_quality_exclusion(tmp_path):
    bars = tmp_path / "bars"
    bars.mkdir()
    (bars / "000001.csv").write_text(
        "date,open,high,low,close,volume,amount\n"
        "2024-01-02,10,10,10,10,100,1000\n"
        "2024-01-03,11,11,11,11,100,1100\n",
        encoding="utf-8",
    )
    exclusions = tmp_path / "exclusions.csv"
    exclusions.write_text("symbol,date,reason\n000001,2024-01-02,bad_ohlc\n", encoding="utf-8")
    from market_data.csv_source import CsvDataSource

    source = CsvDataSource(str(bars), data_quality_exclusions_path=str(exclusions))
    assert source.get_bar("000001", date(2024, 1, 2)) is None
    assert source.get_bar("000001", date(2024, 1, 3)) is not None
    assert "000001" not in source.get_universe(date(2024, 1, 2))


def test_csv_source_applies_explicit_price_adjustment_mode(tmp_path):
    bars = tmp_path / "bars"
    bars.mkdir()
    (bars / "000001.csv").write_text(
        "date,open,high,low,close,volume,amount,adj_factor,prev_close\n"
        "2024-01-02,10,12,9,11,100,1100,2,9\n",
        encoding="utf-8",
    )
    raw = CsvDataSource(str(bars), volume_unit="shares", price_adjustment="raw")
    adjusted = CsvDataSource(str(bars), volume_unit="shares", price_adjustment="adjusted")
    raw_bar = raw.get_bar("000001", date(2024, 1, 2))
    adjusted_bar = adjusted.get_bar("000001", date(2024, 1, 2))
    assert raw_bar.close == 11
    assert raw_bar.prev_close == 9
    assert adjusted_bar.close == 22
    assert adjusted_bar.prev_close == 18
    assert adjusted_bar.amount == 2200
    assert adjusted_bar.price_mode == "adjusted"
    assert adjusted.get_price_adjustment_metadata()["configured_mode"] == "adjusted"


def test_validator_reports_warning_categories():
    bars = {
        "000001": [
            Bar("000001", date(2024, 1, 2), 10, 10, 10, 10, 0, 0),
            Bar("000001", date(2024, 1, 3), 10, 10, 10, 10, 100, 1000),
        ]
    }
    report = DataValidator().validate_all(bars)
    # validate_all has no source-level category aggregation; its warnings are
    # still retained for callers that need per-symbol diagnostics.
    assert any("zero volume" in warning for warning in report.warnings)


def test_duplicate_sell_orders_cannot_reserve_same_shares():
    portfolio = PortfolioTracker(100_000)
    portfolio.positions()["000001"] = Position(
        "000001", quantity=1_000, settled_quantity=1_000, avg_cost=10
    )
    broker = SimulatedBroker()
    broker.set_portfolio(portfolio)
    first = Order("one", "000001", OrderSide.SELL, 600, timestamp=date(2024, 1, 2))
    second = Order("two", "000001", OrderSide.SELL, 500, timestamp=date(2024, 1, 2))
    assert broker.receive_order(first) is None
    reason = broker.receive_order(second)
    assert reason is not None
    assert second.status == OrderStatus.REJECTED


def test_pending_buy_orders_reserve_cash(tmp_path):
    from market_data.csv_source import CsvDataSource
    import csv

    path = tmp_path / "bars"
    path.mkdir()
    with (path / "000001.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "open", "high", "low", "close", "volume", "amount"])
        writer.writerow(["2024-01-02", 10, 10, 10, 10, 100_000, 1_000_000])
    source = CsvDataSource(str(path), volume_unit="shares")
    portfolio = PortfolioTracker(10_000)
    broker = SimulatedBroker()
    broker.set_data_source(source)
    broker.set_portfolio(portfolio)
    first = Order("buy1", "000001", OrderSide.BUY, 500, timestamp=date(2024, 1, 2))
    second = Order("buy2", "000001", OrderSide.BUY, 500, timestamp=date(2024, 1, 2))
    assert broker.receive_order(first) is None
    assert broker.receive_order(second) is not None


def test_participation_rate_limits_fill_quantity():
    bar = Bar("000001", date(2024, 1, 3), 10, 10, 10, 10, 10_000, 100_000)
    order = Order("one", "000001", OrderSide.BUY, 1_000, timestamp=date(2024, 1, 2))
    portfolio = PortfolioTracker(100_000)
    broker = SimulatedBroker(
        fill_model=NextBarOpenFill(),
        max_participation_rate=0.05,
        max_pending_sessions=2,
    )
    broker.set_portfolio(portfolio)
    assert broker.receive_order(order) is None
    fills = broker.process_pending_orders(date(2024, 1, 3), {"000001": bar})
    assert len(fills) == 1
    assert fills[0].quantity == 500
    assert fills[0].client_order_id == order.client_order_id
    assert order.execution_timestamp == fills[0].execution_timestamp
    assert order.status == OrderStatus.PARTIALLY_FILLED


def test_partial_fills_assess_minimum_commission_once_per_order():
    from datetime import date

    portfolio = PortfolioTracker(100_000)
    broker = SimulatedBroker(max_participation_rate=0.05, max_pending_sessions=3)
    broker.set_portfolio(portfolio)
    order = Order("partial-fee", "000001", OrderSide.BUY, 1_000, timestamp=date(2024, 1, 2))
    assert broker.receive_order(order) is None
    first_bar = Bar("000001", date(2024, 1, 3), 10, 10, 10, 10, 10_000, 100_000)
    second_bar = Bar("000001", date(2024, 1, 4), 10, 10, 10, 10, 10_000, 100_000)
    first = broker.process_pending_orders(date(2024, 1, 3), {"000001": first_bar})
    second = broker.process_pending_orders(date(2024, 1, 4), {"000001": second_bar})
    assert [fill.quantity for fill in first + second] == [500, 500]
    assert abs(sum(fill.commission for fill in first + second) - 5.0) < 1e-9
    assert abs(order.commission - 5.0) < 1e-9
    assert order.status == OrderStatus.FILLED


def test_board_limit_is_date_aware():
    assert price_limit_ratio("300001", date(2020, 7, 1)) == 0.10
    assert price_limit_ratio("300001", date(2021, 1, 1)) == 0.20
    assert price_limit_ratio("430001", date(2024, 1, 1)) == 0.30


def test_missing_prediction_is_not_returned_as_a_candidate(tmp_path):
    path = tmp_path / "predictions.csv"
    path.write_text(
        "stock_code,date,composite_score\n000001.SZ,20240102,0\n",
        encoding="utf-8",
    )
    source = PredictionDataSource(str(path), encoding="utf-8").load()
    assert source.get_top_stocks(date(2024, 1, 2), min_score=0) == ["000001.SZ"]
    assert source.get_top_stocks(date(2024, 1, 3), min_score=0) == []
    assert not source.has_prediction("000001.SZ", date(2024, 1, 3))


def test_model_strategy_uses_prediction_before_backtest_window(tmp_path):
    from backtest.application.model_strategy import ModelBasedStrategy

    path = tmp_path / "predictions.csv"
    path.write_text(
        "stock_code,date,composite_score\n000001.SZ,20240102,10\n",
        encoding="utf-8",
    )
    source = PredictionDataSource(str(path), encoding="utf-8").load()
    strategy = ModelBasedStrategy(source)
    assert strategy._get_prev_trading_day(date(2024, 1, 3)) == date(2024, 1, 2)
