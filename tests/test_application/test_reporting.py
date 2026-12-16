import json
from datetime import date
from types import SimpleNamespace

from backtest.application.reporting import write_result_json, write_run_artifacts
from backtest.config import BacktestConfig


def test_result_json_serializes_dates_and_creates_parent_directory(tmp_path):
    path = tmp_path / "nested" / "results.json"

    written_path = write_result_json(path, {"date": date(2024, 1, 2)})

    assert written_path == str(path)
    assert json.loads(path.read_text(encoding="utf-8")) == {"date": "2024-01-02"}


def test_custom_run_artifact_payload_keeps_legacy_filename_and_fields(tmp_path):
    config = BacktestConfig(
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 2),
        output_dir=str(tmp_path),
        generate_report=True,
        generate_plots=False,
    )
    context = SimpleNamespace(
        nav_series=[(date(2024, 1, 2), 101.0)],
        daily_returns=[0.01],
        trade_log=[],
        stop_reason="End of date range",
        run_metadata={"config_sha256": "abc"},
    )

    report_path = write_run_artifacts(
        config,
        {"stats": {"total_return": 0.01}},
        context,
        result_filename="backtest_results.json",
        result_payload={
            "config_name": "unit-test",
            "start_date": config.start_date,
            "end_date": config.end_date,
            "initial_cash": config.initial_cash,
            "prediction_stats": {"rows": 4},
        },
    )

    payload = json.loads((tmp_path / "backtest_results.json").read_text(encoding="utf-8"))
    assert report_path == str(tmp_path / "report.html")
    assert payload["nav_series"] == [["2024-01-02", 101.0]]
    assert payload["config_name"] == "unit-test"
    assert payload["start_date"] == "2024-01-01"
    assert payload["end_date"] == "2024-01-02"
    assert payload["initial_cash"] == config.initial_cash
    assert payload["prediction_stats"] == {"rows": 4}
    assert not (tmp_path / "report.html").exists()


def test_disabled_reporting_does_not_create_artifact_directory(tmp_path):
    output_dir = tmp_path / "disabled"
    config = BacktestConfig(
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 2),
        output_dir=str(output_dir),
        generate_report=False,
    )

    report_path = write_run_artifacts(
        config,
        {},
        SimpleNamespace(),
    )

    assert report_path == ""
    assert not output_dir.exists()
