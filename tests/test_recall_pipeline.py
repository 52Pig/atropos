import csv
import gzip
import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backtest.config import BacktestConfig
from market_data.csv_source import CsvDataSource
from market_data.prepare_pit_daily import write_point_in_time_fundamentals
from recall.library import Beta, Illiquidity, Momentum, Reversal, RSI, Turnover, Volatility
from backtest.recall_pipeline.config import RecallPipelineConfig
from backtest.recall_pipeline.data import load_memory_data_source
from backtest.recall_pipeline.factor_compute import compute_factor_matrix
from backtest.recall_pipeline.evaluation_dataset import build_evaluation_dataset
from backtest.recall_pipeline.label_evaluation import evaluate_outputs
from backtest.recall_pipeline.factors import build_factors
from backtest.recall_pipeline.html_report import generate_combined_stage1_index
from backtest.recall_pipeline.metrics import analyze_factor_matrices, average_ranks
from backtest.recall_pipeline.neutralization import neutralize_scores
from backtest.recall_pipeline.models import ScoreSoftmaxAllocator
from backtest.recall_pipeline.pipeline import RecallPipelineRunner
from backtest.recall_pipeline.point_in_time import PointInTimeDataSource
from backtest.recall_pipeline.storage import ArtifactManifest, fingerprint, read_git_provenance
from backtest.application.factory import build_data_source
from backtest.recall_pipeline.storage import describe_csv_inputs


def _write_market_data(root, start, end, symbols=8):
    root.mkdir(parents=True)
    days = []
    day = start
    while day <= end:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)

    for symbol_index in range(symbols):
        symbol = f"{symbol_index + 1:06d}"
        path = root / f"{symbol}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["date", "open", "high", "low", "close", "volume", "amount", "adj_factor"]
            )
            price = 10.0 + symbol_index
            for day_index, current_day in enumerate(days):
                daily_move = ((day_index + symbol_index * 3) % 7 - 3) * 0.001
                opening = price
                closing = price * (1.0 + daily_move)
                high = max(opening, closing) * 1.002
                low = min(opening, closing) * 0.998
                volume = 1_000_000
                amount = volume * (opening + closing) / 2
                writer.writerow(
                    [
                        current_day.isoformat(),
                        f"{opening:.6f}",
                        f"{high:.6f}",
                        f"{low:.6f}",
                        f"{closing:.6f}",
                        volume,
                        f"{amount:.2f}",
                        1.0,
                    ]
                )
                price = closing


def test_factor_specific_candidate_quantile_can_select_all_positive_scores(pipeline_runner):
    matrix = np.arange(8, dtype=np.float64).reshape(1, 8)
    symbols = [f"{index:06d}" for index in range(1, 9)]
    day = date(2021, 1, 4)

    targets = pipeline_runner._factor_targets(
        matrix,
        symbols,
        [day],
        "long",
        quantile=1.0,
        candidate_limit=3,
    )

    assert list(targets[day]) == ["000006", "000007", "000008"]


@pytest.fixture
def pipeline_runner(tmp_path):
    market_root = tmp_path / "market"
    start = date(2021, 1, 4)
    end = date(2021, 2, 12)
    _write_market_data(market_root, date(2020, 11, 2), end)
    (market_root / "000300.csv").write_text(
        (market_root / "000001.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    backtest = BacktestConfig(
        name="pipeline_test",
        start_date=start,
        end_date=end,
        initial_cash=1_000_000.0,
        data_root=str(market_root),
        price_adjustment="raw",
        volume_unit="shares",
        exclude_suspended=True,
        max_position_pct=1.0,
        max_sector_pct=1.0,
        max_drawdown_stop=0.0,
        max_participation_rate=1.0,
        generate_report=False,
        generate_plots=False,
    )
    pipeline = RecallPipelineConfig(
        backtest=backtest,
        output_root=str(tmp_path / "output"),
        pipeline_id="offline_test",
        factors=[
            {
                "type": "Momentum",
                "name": "momentum_2",
                "params": {"days": 2, "skip_recent": 0},
                "status": "published",
                "version": "1.0.0",
                "release": {
                    "released_at": "2021-01-01",
                    "approved_by": "test",
                    "evidence": "offline fixture",
                },
            },
            {
                "type": "Reversal",
                "name": "reversal_2",
                "params": {"days": 2},
                "status": "exploratory",
            },
        ],
        forward_horizons=[1, 3],
        factor_quantile=0.25,
        minimum_cross_section=5,
        candidate_per_factor=3,
        top_n=3,
        maximum_position_weight=0.5,
        target_invested_weight=0.9,
        warmup_calendar_days=30,
    )
    return RecallPipelineRunner(pipeline)


def test_factor_metrics_identify_exact_rank_and_value_duplicates():
    dates = [date(2021, 1, 4), date(2021, 1, 5), date(2021, 1, 6)]
    symbols = ["a", "b", "c", "d", "e"]
    assert average_ranks(np.asarray([1.0, 1.0, 2.0])).tolist() == [1.5, 1.5, 3.0]
    scores = np.tile(np.arange(5, dtype=float), (3, 1))
    returns = np.tile(np.asarray([-0.1, -0.05, 0.0, 0.05, 0.1]), (3, 1))
    analysis = analyze_factor_matrices(
        dates,
        symbols,
        {"factor_a": scores, "factor_b": scores.copy()},
        {1: returns},
        ["factor_a", "factor_b"],
        0.2,
        3,
        1e-12,
        0.995,
    )
    pair = analysis["factor_correlation"][0]
    assert pair["exact_duplicate"] is True
    assert pair["exact_score_match_ratio"] == 1.0
    summary = analysis["factor_summary"]["factor_a"]["horizons"]["1"]
    assert summary["ic"]["mean"] == pytest.approx(1.0)
    assert summary["rank_ic"]["mean"] == pytest.approx(1.0)
    assert (
        summary["long_top"]["mean_forward_return"] > summary["long_bottom"]["mean_forward_return"]
    )
    assert "annualized_return" not in summary["long_top"]
    daily_bottom_returns = [
        row["long_bottom_return"]
        for row in analysis["daily_metrics"]
        if row["factor"] == "factor_a"
    ]
    assert summary["short_bottom_directional_diagnostic"]["mean_forward_spread"] == pytest.approx(
        -np.mean(daily_bottom_returns)
    )


def test_combined_report_omits_missing_inputs_deduplicates_and_sorts(tmp_path):
    source_dirs = [tmp_path / "older", tmp_path / "newer"]
    catalog_entries = [
        [
            ("small_size", False, 0.0),
            ("value_bp", True, 0.1),
        ],
        [
            ("small_size", True, 0.2),
            ("value_ep_ttm", True, 0.05),
        ],
    ]

    for run_id, (source_dir, factors) in enumerate(zip(source_dirs, catalog_entries)):
        (source_dir / "reports" / "factors").mkdir(parents=True)
        (source_dir / "manifest.json").write_text(
            json.dumps({"run_id": f"run-{run_id}"}), encoding="utf-8"
        )
        catalog = []
        for name, input_available, annual_return in factors:
            catalog.append(
                {
                    "name": name,
                    "version": "1",
                    "status": "exploratory",
                    "ic_acceptance": {"input_available": input_available},
                    "backtests": {
                        "long": {
                            "summary": {
                                "stats": {"annual_return": annual_return, "max_drawdown": 0.1}
                            }
                        }
                    },
                }
            )
            detail = source_dir / "reports" / "factors" / name / "1" / "report.html"
            detail.parent.mkdir(parents=True, exist_ok=True)
            detail.write_text("factor report", encoding="utf-8")
        (source_dir / "factor_catalog.json").write_text(json.dumps(catalog), encoding="utf-8")

    report_path = generate_combined_stage1_index(source_dirs[1], source_dirs)
    report = report_path.read_text(encoding="utf-8")

    assert report.count("<td><a href=") == 3
    assert "missing_input" not in report
    assert report.index(">small_size</a>") < report.index(">value_bp</a>")
    assert report.index(">value_bp</a>") < report.index(">value_ep_ttm</a>")
    assert report.count("small_size</a>") == 1
    assert "run-1" in report


def test_shared_evaluation_dataset_builds_recall_and_rank_targets(tmp_path):
    input_root = tmp_path / "pit"
    year_root = input_root / "2000"
    year_root.mkdir(parents=True)
    dates = [date(2000, 1, 3) + timedelta(days=index) for index in range(8)]
    trading_dates = [day for day in dates if day.weekday() < 5]
    assert len(trading_dates) >= 6

    for day_index, day in enumerate(trading_dates):
        records = {}
        for symbol, final_close in (
            ("000001", 105.0),
            ("000002", 104.0),
            ("000003", 103.0),
        ):
            close = 100.0 + (final_close - 100.0) * day_index / 5
            records[symbol] = {
                "i": {
                    "trade_date": day.strftime("%Y%m%d"),
                    "front_adjusted": False,
                    "adjustment_basis_uses_future_actions": False,
                    "name": "Example",
                    "post_close": {"bar_close": close, "daily_volume": 100},
                },
                "d": [],
            }
        (year_root / f"hs_quant_base_{day:%Y%m%d}.json").write_text(
            json.dumps(records), encoding="utf-8"
        )

    output_root = tmp_path / "output" / "evaluation_datasets" / "v1"
    build_evaluation_dataset(
        input_root,
        output_root,
        trading_dates[0],
        trading_dates[-1],
        minimum_listing_sessions=0,
        rank_target_count=1,
    )

    all_labels = list(csv.DictReader((output_root / "labels" / "200001.csv").open()))
    labels = [row for row in all_labels if row["signal_date"] == trading_dates[0].isoformat()]
    assert [row["symbol"] for row in labels] == ["000001", "000002", "000003"]
    assert [row["recall_target"] for row in labels] == ["true", "true", "false"]
    assert [row["rank_target"] for row in labels] == ["true", "false", "false"]
    assert all(row["label_status"] == "valid" for row in labels)
    incomplete = [row for row in all_labels if row["signal_date"] == trading_dates[-1].isoformat()]
    assert all(row["label_status"] == "not_matured" for row in incomplete)


def test_label_evaluation_compares_top_candidates_with_shared_targets(tmp_path):
    dataset_root = tmp_path / "dataset"
    labels_root = dataset_root / "labels"
    labels_root.mkdir(parents=True)
    (dataset_root / "manifest.json").write_text(
        json.dumps(
            {
                "dataset_version": "v1",
                "target_definition": {"recall_target": "5d > 3%", "rank_target": "top 20"},
            }
        ),
        encoding="utf-8",
    )
    with (dataset_root / "daily_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["signal_date"])
        writer.writeheader()
        writer.writerows([{"signal_date": "2021-01-04"}, {"signal_date": "2021-01-05"}])
    label_fields = [
        "signal_date",
        "symbol",
        "forward_end_date",
        "forward_return_5d",
        "recall_target",
        "rank_target",
        "label_status",
    ]
    with (labels_root / "202101.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=label_fields)
        writer.writeheader()
        writer.writerows(
            [
                {
                    "signal_date": "2021-01-04",
                    "symbol": symbol,
                    "forward_end_date": "2021-01-11",
                    "forward_return_5d": value,
                    "recall_target": recall_target,
                    "rank_target": rank_target,
                    "label_status": "valid",
                }
                for symbol, value, recall_target, rank_target in [
                    ("000001", "0.10", "true", "true"),
                    ("000002", "0.04", "true", "false"),
                    ("000003", "0.00", "false", "false"),
                    ("000004", "-0.02", "false", "false"),
                ]
            ]
            + [
                {
                    "signal_date": "2021-01-05",
                    "symbol": "000001",
                    "forward_end_date": "",
                    "forward_return_5d": "",
                    "recall_target": "",
                    "rank_target": "",
                    "label_status": "not_matured",
                }
            ]
        )

    recall_dir = tmp_path / "recall"
    holding_root = recall_dir / "holdings" / "example_factor"
    holding_root.mkdir(parents=True)
    (recall_dir / "manifest.json").write_text(
        json.dumps({"stage": "stage1", "run_id": "run-1"}), encoding="utf-8"
    )
    (recall_dir / "factor_catalog.json").write_text(
        json.dumps(
            [
                {
                    "name": "example_factor",
                    "version": "1",
                    "backtests": {
                        "long": {
                            "summary": {
                                "stats": {
                                    "annual_return": 0.1,
                                    "total_return": 0.5,
                                    "max_drawdown": 0.2,
                                    "sharpe_ratio": 1.0,
                                },
                                "benchmark_total_return": 0.2,
                            }
                        }
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    holding_fields = ["date", "symbol", "rank", "side"]
    for day, symbols in (("20210104", ["000001", "000003", "000004"]), ("20210105", ["000001"])):
        with (holding_root / f"{day}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=holding_fields)
            writer.writeheader()
            writer.writerows(
                {
                    "date": "2021-01-04" if day == "20210104" else "2021-01-05",
                    "symbol": symbol,
                    "rank": rank,
                    "side": "long",
                }
                for rank, symbol in enumerate(symbols, start=1)
            )

    result_dir = evaluate_outputs(recall_dir, dataset_root, recall_top_n=3)
    assert result_dir.parent == recall_dir.parent / "evaluations"
    assert not (dataset_root / "evaluations").exists()
    with pytest.raises(ValueError, match="shared label store"):
        evaluate_outputs(recall_dir, dataset_root, output_root=dataset_root / "reports")
    summary = list(csv.DictReader((result_dir / "summary.csv").open(encoding="utf-8")))[0]
    assert summary["evaluated_days"] == "1"
    assert summary["not_matured_days"] == "1"
    assert float(summary["precision_recall_target_mean"]) == pytest.approx(1 / 3)
    assert float(summary["recall_recall_target_mean"]) == pytest.approx(0.5)
    assert float(summary["lift_recall_target_mean"]) == pytest.approx(2 / 3)
    assert float(summary["rank_target_coverage_mean"]) == pytest.approx(1.0)


def test_neutralization_removes_market_cap_and_industry_exposures():
    class ExposureSource:
        market_caps = {f"s{index}": float(10**index) for index in range(8)}
        industries = {f"s{index}": "A" if index % 2 else "B" for index in range(8)}

        def get_fundamentals(self, symbols, day, fields):
            return {symbol: {"market_cap": self.market_caps[symbol]} for symbol in symbols}

        def get_sector(self, symbol, day):
            return self.industries[symbol]

    symbols = sorted(ExposureSource.market_caps)
    scores = {
        symbol: float(index * index + (index % 2) * 4) for index, symbol in enumerate(symbols)
    }
    residuals = neutralize_scores(
        scores,
        date(2021, 1, 4),
        ExposureSource(),
        "market_cap_and_industry",
    )
    values = np.asarray([residuals[symbol] for symbol in symbols])
    log_market_caps = np.asarray([np.log(ExposureSource.market_caps[symbol]) for symbol in symbols])
    assert np.dot(values, log_market_caps - log_market_caps.mean()) == pytest.approx(0.0)
    for industry in ("A", "B"):
        group_values = [
            residuals[symbol] for symbol in symbols if ExposureSource.industries[symbol] == industry
        ]
        assert np.mean(group_values) == pytest.approx(0.0)


def test_neutralization_fails_when_requested_exposure_is_missing():
    class IncompleteSource:
        def get_fundamentals(self, symbols, day, fields):
            return {symbol: {} for symbol in symbols}

    with pytest.raises(ValueError, match="Missing valid point-in-time market_cap"):
        neutralize_scores(
            {"a": 1.0, "b": 2.0, "c": 3.0},
            date(2021, 1, 4),
            IncompleteSource(),
            "market_cap",
        )


def test_csv_metadata_exposes_point_in_time_market_cap_and_industry(tmp_path):
    market_root = tmp_path / "market"
    market_root.mkdir()
    metadata_path = tmp_path / "metadata.csv"
    metadata_path.write_text(
        "symbol,date,industry,market_cap\n"
        "000001,2020-01-01,Technology,100\n"
        "000001,2022-01-01,Finance,200\n",
        encoding="utf-8",
    )
    source = CsvDataSource(str(market_root), sector_data_path=str(metadata_path))
    assert source.get_sector("000001", date(2021, 1, 1)) == "Technology"
    assert (
        source.get_fundamentals(["000001"], date(2021, 1, 1), ["market_cap"])["000001"][
            "market_cap"
        ]
        == 100.0
    )
    assert source.get_sector("000001", date(2022, 1, 1)) == "Finance"


def test_csv_metadata_exposes_point_in_time_valuation_fields(tmp_path):
    market_root = tmp_path / "market"
    market_root.mkdir()
    metadata_path = tmp_path / "metadata.csv"
    metadata_path.write_text(
        "symbol,date,pe_ratio,pb_ratio\n000001,2020-01-01,12.5,1.8\n000001,2022-01-01,10.0,1.5\n",
        encoding="utf-8",
    )
    source = CsvDataSource(str(market_root), sector_data_path=str(metadata_path))
    fundamentals = source.get_fundamentals(["000001"], date(2021, 1, 1), ["pe_ratio", "pb_ratio"])
    assert fundamentals["000001"] == {"pe_ratio": 12.5, "pb_ratio": 1.8}
    assert {"pe_ratio", "pb_ratio"}.issubset(source.get_metadata_coverage()["capabilities"])


def test_csv_source_reads_valuation_fields_from_the_signal_dates_partition(tmp_path):
    market_root = tmp_path / "market"
    market_root.mkdir()
    for symbol in ("000001", "000300"):
        (market_root / f"{symbol}.csv").write_text(
            "date,open,high,low,close,volume,amount,adj_factor\n"
            "2021-01-04,10,10,10,10,10000,100000,1\n"
            "2021-01-05,11,11,11,11,10000,110000,1\n",
            encoding="utf-8",
        )
    pit_root = tmp_path / "pit-fundamentals"
    pit_root.mkdir()
    (pit_root / "20210105.csv").write_text(
        "symbol,date,market_cap,pe_ratio\n000001,2021-01-05,20000000000,20\n",
        encoding="utf-8",
    )
    reference_root = tmp_path / "historical-reference"
    reference_root.mkdir()
    with gzip.open(reference_root / "20210104.jsonl.gz", "wt", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "partition": "20210104",
                    "data": {"trade_date": "20210104", "code": "000001", "pb_mrq": 1.2},
                }
            )
            + "\n"
        )
    with gzip.open(reference_root / "20210105.jsonl.gz", "wt", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "partition": "20210105",
                    "data": {"trade_date": "20210105", "code": "000001", "pb_mrq": 2.4},
                }
            )
            + "\n"
        )

    source = CsvDataSource(
        str(market_root),
        point_in_time_fundamentals_path=str(pit_root),
        historical_reference_path=str(reference_root),
    )
    second = source.get_fundamentals(
        ["000001"], date(2021, 1, 5), ["market_cap", "pe_ratio", "pb_ratio"]
    )

    assert second["000001"] == {
        "market_cap": 20_000_000_000.0,
        "pe_ratio": 20.0,
        "pb_ratio": 1.2,
    }
    assert {"market_cap", "pe_ratio", "pb_ratio"}.issubset(
        source.get_metadata_coverage()["capabilities"]
    )


def test_pit_fundamental_export_makes_close_facts_available_next_session(tmp_path):
    input_root = tmp_path / "pit"
    year_root = input_root / "2021"
    year_root.mkdir(parents=True)
    output_root = tmp_path / "fundamentals"

    def write_partition(trade_date, market_cap, pe_ttm):
        record = {
            "000001": {
                "i": {
                    "trade_date": trade_date,
                    "daily_feature_availability": "next_trading_day_or_later",
                    "post_close": {
                        "daily_basic_available": True,
                        "daily_basic_coverage": {
                            "supplemental_field_groups": {
                                "ts_code,trade_date,pe_ttm,total_mv,circ_mv": "available"
                            }
                        },
                        "circ_mv": market_cap,
                        "total_mv": market_cap * 2,
                        "pe_ttm": pe_ttm,
                    },
                }
            }
        }
        path = year_root / f"hs_quant_base_{trade_date}.json"
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    write_partition("20210104", 120.0, 12.0)
    write_partition("20210105", 240.0, 24.0)
    partition_count, row_count = write_point_in_time_fundamentals(
        input_root,
        output_root,
        date(2021, 1, 5),
        date(2021, 1, 5),
    )

    with (output_root / "20210105.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert partition_count == 1
    assert row_count == 1
    assert rows == [
        {
            "symbol": "000001",
            "date": "2021-01-05",
            "market_cap": "12000000000.0",
            "total_market_cap": "24000000000.0",
            "pe_ratio": "12.0",
        }
    ]


def test_missing_factor_requirements_are_reported_and_fail_ic_acceptance(pipeline_runner):
    factor_config = replace(
        pipeline_runner.config,
        factors=[
            {
                "script": "recall_size",
                "name": "small_size",
                "status": "exploratory",
                "params": {},
            }
        ],
    )
    runner = RecallPipelineRunner(factor_config)
    factor = runner._build_factors()[0]
    metadata = runner._factor_metadata([factor])[factor.name]
    acceptance = runner._factor_acceptance({"horizons": {"1": {"ic": {"mean": 0.9}}}}, metadata)

    assert metadata["required_fields"] == ["market_cap"]
    assert metadata["missing_fields"] == ["market_cap"]
    assert metadata["input_available"] is False
    assert acceptance["passed"] is False
    assert acceptance["reason"] == "missing point-in-time fields: market_cap"


def test_score_allocator_caps_weights_and_accounts_for_cash():
    allocator = ScoreSoftmaxAllocator(
        target_invested_weight=0.9,
        maximum_position_weight=0.25,
        temperature=0.7,
    )
    weights, cash = allocator.allocate({"a": 5.0, "b": 2.0, "c": 1.0, "d": 0.0})
    assert weights["a"] == pytest.approx(0.25)
    assert max(weights.values()) <= 0.25
    assert sum(weights.values()) + cash == pytest.approx(1.0)
    assert cash == pytest.approx(0.1)


def test_memory_panel_reuses_cache_and_applies_listing_age(tmp_path):
    market_root = tmp_path / "market-panel"
    _write_market_data(market_root, date(2021, 1, 4), date(2021, 2, 12), symbols=3)
    late_symbol_path = market_root / "000003.csv"
    with late_symbol_path.open(encoding="utf-8", newline="") as stream:
        late_rows = [row for row in csv.DictReader(stream) if row["date"] >= "2021-01-20"]
    with late_symbol_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=late_rows[0].keys())
        writer.writeheader()
        writer.writerows(late_rows)
    source = build_data_source(
        BacktestConfig(
            start_date=date(2021, 1, 4),
            end_date=date(2021, 2, 12),
            data_root=str(market_root),
            price_adjustment="raw",
            volume_unit="shares",
            exclude_suspended=True,
        )
    )
    cache_root = tmp_path / "panel-cache"
    input_fingerprint = fingerprint(describe_csv_inputs(market_root))
    memory, dates = load_memory_data_source(
        source,
        date(2021, 1, 25),
        date(2021, 2, 12),
        30,
        cache_root=cache_root,
        data_fingerprint=input_fingerprint,
        minimum_listing_sessions=8,
    )
    first_signal_day = next(day for day in dates if day >= date(2021, 1, 25))
    assert len(memory.get_universe(first_signal_day)) == 2
    cached, cached_dates = load_memory_data_source(
        source,
        date(2021, 1, 25),
        date(2021, 2, 12),
        30,
        cache_root=cache_root,
        data_fingerprint=input_fingerprint,
        minimum_listing_sessions=8,
    )
    assert cached_dates == dates
    assert cached.get_bar("000001", first_signal_day).close == pytest.approx(
        memory.get_bar("000001", first_signal_day).close
    )


@pytest.mark.parametrize(
    "factor",
    [
        Momentum(days=5, skip_recent=1),
        Reversal(days=5),
        Volatility(days=5),
        Turnover(days=5),
        Illiquidity(days=5),
        RSI(days=5),
    ],
    ids=["momentum", "reversal", "volatility", "turnover", "illiquidity", "rsi"],
)
def test_vectorized_builtin_factors_match_bar_calculation(tmp_path, factor):
    market_root = tmp_path / "market-factor-parity"
    start = date(2021, 1, 4)
    end = date(2021, 2, 12)
    _write_market_data(market_root, date(2020, 11, 2), end, symbols=5)
    delayed_symbol_path = market_root / "000005.csv"
    with delayed_symbol_path.open(encoding="utf-8", newline="") as stream:
        delayed_rows = [
            row
            for row in csv.DictReader(stream)
            if not date(2020, 12, 21) <= date.fromisoformat(row["date"]) <= date(2020, 12, 28)
        ]
    with delayed_symbol_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=delayed_rows[0].keys())
        writer.writeheader()
        writer.writerows(delayed_rows)

    source = build_data_source(
        BacktestConfig(
            start_date=start,
            end_date=end,
            data_root=str(market_root),
            price_adjustment="raw",
            volume_unit="shares",
            exclude_suspended=False,
        )
    )
    memory, dates = load_memory_data_source(
        source,
        start,
        end,
        30,
        cache_root=tmp_path / "panel-cache",
        data_fingerprint=fingerprint(describe_csv_inputs(market_root)),
    )
    vectorized = compute_factor_matrix(memory, factor)
    symbol_index = {symbol: index for index, symbol in enumerate(memory.symbols)}
    date_index = {day: index for index, day in enumerate(memory.dates)}

    for day in dates:
        universe = memory.get_universe(day)
        expected = factor.compute(universe, day, memory)
        row = vectorized[date_index[day]]
        for symbol in universe:
            actual = row[symbol_index[symbol]]
            reference = expected[symbol]
            if np.isnan(reference):
                assert np.isnan(actual)
            else:
                assert actual == pytest.approx(reference, rel=1e-10, abs=1e-12)


def test_vectorized_beta_matches_bar_calculation_without_missing_sessions(tmp_path):
    market_root = tmp_path / "market-beta-parity"
    start = date(2021, 1, 4)
    end = date(2021, 2, 12)
    _write_market_data(market_root, date(2020, 8, 3), end, symbols=5)
    (market_root / "000300.csv").write_text(
        (market_root / "000001.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    source = build_data_source(
        BacktestConfig(
            start_date=start,
            end_date=end,
            data_root=str(market_root),
            price_adjustment="raw",
            volume_unit="shares",
            exclude_suspended=False,
        )
    )
    memory, dates = load_memory_data_source(
        source,
        start,
        end,
        180,
        cache_root=tmp_path / "panel-cache",
        data_fingerprint=fingerprint(describe_csv_inputs(market_root)),
    )
    factor = Beta(days=20, benchmark_symbol="000300")
    vectorized = compute_factor_matrix(memory, factor)
    symbol_index = {symbol: index for index, symbol in enumerate(memory.symbols)}
    date_index = {day: index for index, day in enumerate(memory.dates)}

    for day in dates:
        universe = memory.get_universe(day)
        expected = factor.compute(universe, day, memory)
        row = vectorized[date_index[day]]
        for symbol in universe:
            assert row[symbol_index[symbol]] == pytest.approx(expected[symbol], abs=1e-12)


@pytest.mark.parametrize(
    "factor",
    [
        Momentum(days=5, skip_recent=1),
        Reversal(days=5),
        Volatility(days=5),
        Turnover(days=5),
        Illiquidity(days=5),
        RSI(days=5),
        Beta(days=20, benchmark_symbol="000300"),
    ],
    ids=["momentum", "reversal", "volatility", "turnover", "illiquidity", "rsi", "beta"],
)
def test_future_bar_changes_do_not_change_past_factor_scores(tmp_path, factor):
    market_root = tmp_path / "market-no-lookahead"
    start = date(2021, 1, 4)
    end = date(2021, 2, 12)
    _write_market_data(market_root, date(2020, 11, 2), end, symbols=5)
    source = build_data_source(
        BacktestConfig(
            start_date=start,
            end_date=end,
            data_root=str(market_root),
            price_adjustment="raw",
            volume_unit="shares",
            exclude_suspended=False,
        )
    )
    memory, _ = load_memory_data_source(
        source,
        start,
        end,
        30,
        cache_root=tmp_path / "panel-cache",
        data_fingerprint=fingerprint(describe_csv_inputs(market_root)),
    )
    cutoff = date(2021, 1, 25)
    cutoff_index = memory.dates.index(cutoff)
    original = compute_factor_matrix(memory, factor)
    changed_panel = np.array(memory._panel, copy=True)
    changed_panel[cutoff_index + 1 :, :, 0:6] *= 3.0
    changed_panel[cutoff_index + 1 :, :, 6] *= 2.0
    changed_source = SimpleNamespace(
        _panel=changed_panel,
        _source=memory._source,
        dates=memory.dates,
        symbols=memory.symbols,
    )

    changed = compute_factor_matrix(changed_source, factor)

    np.testing.assert_allclose(
        changed[: cutoff_index + 1],
        original[: cutoff_index + 1],
        equal_nan=True,
    )


def test_momentum_respects_its_calendar_lookback_window(tmp_path):
    market_root = tmp_path / "market-momentum-gap"
    start = date(2021, 1, 4)
    end = date(2021, 2, 12)
    _write_market_data(market_root, date(2020, 11, 2), end, symbols=5)
    symbol_path = market_root / "000001.csv"
    with symbol_path.open(encoding="utf-8", newline="") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if not date(2020, 12, 1) <= date.fromisoformat(row["date"]) <= date(2021, 1, 8)
        ]
    with symbol_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    source = build_data_source(
        BacktestConfig(
            start_date=start,
            end_date=end,
            data_root=str(market_root),
            price_adjustment="raw",
            volume_unit="shares",
            exclude_suspended=False,
        )
    )
    memory, _ = load_memory_data_source(
        source,
        start,
        end,
        30,
        cache_root=tmp_path / "panel-cache",
        data_fingerprint=fingerprint(describe_csv_inputs(market_root)),
    )
    factor = Momentum(days=5, skip_recent=1)
    signal_day = date(2021, 1, 13)
    symbol_index = memory.symbols.index("000001")
    date_index = memory.dates.index(signal_day)

    actual = compute_factor_matrix(memory, factor)[date_index, symbol_index]
    expected = factor.compute(["000001"], signal_day, memory)["000001"]

    assert np.isnan(actual)
    assert np.isnan(expected)


def test_custom_factor_cannot_request_bars_after_its_signal_date():
    signal_day = date(2021, 1, 4)
    source = build_data_source(
        BacktestConfig(
            start_date=signal_day,
            end_date=signal_day + timedelta(days=5),
            data_root=".",
        )
    )
    restricted_source = PointInTimeDataSource(source, signal_day)

    with pytest.raises(ValueError, match="after the signal date"):
        restricted_source.get_bars(["000001"], signal_day, signal_day + timedelta(days=1))


def test_recall_script_builds_one_named_factor_route():
    factor = build_factors(
        [{"script": "recall_momentum", "name": "momentum_route", "params": {"days": 2}}]
    )[0]

    assert isinstance(factor, Momentum)
    assert factor.name == "momentum_route"
    assert factor.days == 2


def test_recall_script_names_cannot_escape_recall_directory():
    with pytest.raises(ValueError, match="must start with recall_"):
        build_factors([{"script": "..\\external", "name": "outside", "params": {}}])


def test_recall_strategy_script_name_requires_recall_prefix():
    with pytest.raises(ValueError, match="must start with recall_"):
        build_factors([{"script": "momentum", "name": "momentum_route", "params": {}}])


def test_pipeline_runs_three_independent_stages_and_verifies_artifacts(pipeline_runner):
    stage1 = pipeline_runner.run_stage1()
    stage2 = pipeline_runner.run_stage2()
    stage3 = pipeline_runner.run_stage3()
    assert stage1["stage"] == "stage1"
    assert stage2["stage"] == "stage2"
    assert stage3["stage"] == "stage3"

    run_root = pipeline_runner.run_root
    assert run_root == (
        Path(pipeline_runner.config.output_root).resolve()
        / pipeline_runner.config.pipeline_id
        / pipeline_runner.run_id
    )
    assert pipeline_runner._stage_root("stage1") == run_root / "recall"
    assert pipeline_runner._stage_root("stage2") == run_root / "rank"
    assert pipeline_runner._stage_root("stage3") == run_root / "portfolio"
    factor_days = sorted((run_root / "recall" / "holdings" / "momentum_2").glob("*.csv"))
    assert len(factor_days) == len(pipeline_runner._signal_dates())
    assert (run_root / "recall" / "factor_correlation.csv").is_file()
    assert (run_root / "recall" / "factor_correlation_matrix.csv").is_file()
    assert (run_root / "recall" / "factor_rank_correlation_matrix.csv").is_file()
    with (run_root / "recall" / "factor_catalog.json").open(encoding="utf-8") as stream:
        factor_catalog = json.load(stream)
    catalog_by_name = {record["name"]: record for record in factor_catalog}
    assert catalog_by_name["momentum_2"]["status"] == "published"
    assert catalog_by_name["reversal_2"]["status"] == "exploratory"
    release_path = (
        run_root / "recall" / "published" / "momentum_2" / "1.0.0" / "factor_release.json"
    )
    assert release_path.is_file()
    assert "release_artifact" not in catalog_by_name["reversal_2"]
    with (run_root / "recall" / "holdings" / "momentum_2" / "20210104.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        published_holdings = list(csv.DictReader(stream))
    assert all(row["factor_status"] == "published" for row in published_holdings)
    assert "published/momentum_2/1.0.0/factor_release.json" in stage1["outputs"]
    assert (run_root / "rank" / "predictions" / "20210104.csv").is_file()
    with (run_root / "rank" / "model.json").open(encoding="utf-8") as stream:
        selection_model = json.load(stream)
    assert [factor["name"] for factor in selection_model["input_factors"]] == ["momentum_2"]
    assert selection_model["input_stage"] == str(run_root / "recall")
    allocation_path = run_root / "portfolio" / "allocations" / "20210104.csv"
    with allocation_path.open(encoding="utf-8", newline="") as stream:
        allocations = list(csv.DictReader(stream))
    assert sum(float(row["weight"]) for row in allocations) == pytest.approx(1.0)
    assert any(row["symbol"] == "CASH" for row in allocations)
    with (run_root / "recall" / "backtest_summary.json").open(encoding="utf-8") as stream:
        backtests = json.load(stream)
    assert backtests
    assert {(result["factor_name"], result["factor_status"]) for result in backtests} == {
        ("momentum_2", "published"),
        ("reversal_2", "exploratory"),
    }
    assert all(result["benchmark_symbol"] == "000300" for result in backtests)
    assert all(result["benchmark_coverage"]["complete"] for result in backtests)
    assert all(result["timing_violations"] == [] for result in backtests)
    catalog_record = {record["name"]: record for record in factor_catalog}["momentum_2"]
    assert catalog_record["ic_acceptance"]["horizon"] == 1
    assert catalog_record["ic_acceptance"]["threshold"] == pytest.approx(0.5)
    assert catalog_record["ic_acceptance"]["passed"] is False
    recall_report = run_root / "recall" / "report.html"
    version_report = (
        run_root / "recall" / "reports" / "factors" / "momentum_2" / "1.0.0" / "report.html"
    )
    assert recall_report.is_file()
    assert version_report.is_file()
    report_html = version_report.read_text(encoding="utf-8")
    assert "momentum_2" in report_html
    assert "1.0.0" in report_html
    assert "年化收益" in report_html
    assert "最大回撤" in report_html
    assert "年化波动" in report_html
    assert "沪深300" in report_html
    assert "IC 均值" in report_html
    assert "RankIC 均值" in report_html
    assert "ICIR" in report_html
    assert "reports/factors/momentum_2/1.0.0/report.html" in stage1["outputs"]
    rank_report = (
        run_root
        / "rank"
        / "reports"
        / "ranker"
        / "equal_weight_factor_ranker"
        / "1"
        / "report.html"
    )
    portfolio_report = (
        run_root / "portfolio" / "reports" / "portfolio" / "score_softmax" / "1" / "report.html"
    )
    assert rank_report.is_file()
    assert portfolio_report.is_file()
    assert "reports/ranker/equal_weight_factor_ranker/1/report.html" in stage2["outputs"]
    assert "reports/portfolio/score_softmax/1/report.html" in stage3["outputs"]

    verified = ArtifactManifest.verify(run_root / "portfolio", "stage3")
    assert verified["upstream_fingerprints"]["stage2"] == fingerprint(
        ArtifactManifest.verify(run_root / "rank", "stage2")
    )
    assert stage3["outputs"]
    with (run_root / "run_manifest.json").open(encoding="utf-8") as stream:
        run_manifest = json.load(stream)
    assert run_manifest["data_fingerprint"] == pipeline_runner.data_fingerprint
    assert run_manifest["code_fingerprint"] == pipeline_runner.code_fingerprint
    assert run_manifest["git_commit"] == pipeline_runner.git_provenance["git_commit"]
    assert run_manifest["stages"]["stage1"]["directory"] == "recall"
    assert run_manifest["stages"]["stage2"]["directory"] == "rank"
    assert run_manifest["stages"]["stage3"]["directory"] == "portfolio"
    assert run_manifest["stages"]["stage1"]["manifest"] == "recall/manifest.json"
    assert run_manifest["stage_configurations"]["stage2"]["selection_model"] == {
        "type": "equal_weight_factor_ranker",
        "version": "1",
    }
    assert run_manifest["stage_configurations"]["stage3"]["allocation_model"] == {
        "type": "score_softmax",
        "version": "1",
    }
    assert all(stage["status"] == "complete" for stage in run_manifest["stages"].values())
    stage1_manifest = ArtifactManifest.verify(run_root / "recall", "stage1")
    assert stage1_manifest["git_commit"] == run_manifest["git_commit"]

    changed_config = replace(
        pipeline_runner.config,
        selection_model={"type": "equal_weight_factor_ranker", "version": "2"},
    )
    changed_runner = RecallPipelineRunner(changed_config)
    assert changed_runner.run_root == run_root
    reused_stage1 = changed_runner.run_stage1()
    assert reused_stage1["config_fingerprint"] == stage1["config_fingerprint"]
    with pytest.raises(ValueError, match="stale"):
        changed_runner.run_stage2()
    changed_runner.run_stage2(force=True)
    with (run_root / "run_manifest.json").open(encoding="utf-8") as stream:
        refreshed_run_manifest = json.load(stream)
    assert refreshed_run_manifest["stages"]["stage2"]["status"] == "complete"
    assert refreshed_run_manifest["stages"]["stage3"]["status"] == "missing"
    with pytest.raises(FileNotFoundError):
        ArtifactManifest.verify(run_root / "portfolio", "stage3")
    changed_runner.run_stage3()


def test_stage1_parallel_factor_workers_produce_same_daily_artifacts(pipeline_runner):
    base_output = pipeline_runner.run_root.parent
    parallel_runner = RecallPipelineRunner(
        replace(
            pipeline_runner.config,
            output_root=str(base_output / "parallel"),
            factor_workers=2,
        )
    )
    serial_runner = RecallPipelineRunner(
        replace(
            pipeline_runner.config,
            output_root=str(base_output / "serial"),
            factor_workers=1,
        )
    )

    parallel_runner.run_stage1()
    serial_runner.run_stage1()

    for factor_name in ("momentum_2", "reversal_2"):
        parallel_files = sorted(
            (parallel_runner.run_root / "recall" / "holdings" / factor_name).glob("*.csv")
        )
        serial_files = sorted(
            (serial_runner.run_root / "recall" / "holdings" / factor_name).glob("*.csv")
        )
        assert [path.name for path in parallel_files] == [path.name for path in serial_files]
        assert [path.read_bytes() for path in parallel_files] == [
            path.read_bytes() for path in serial_files
        ]

    with (parallel_runner.run_root / "recall" / "backtest_summary.json").open(
        encoding="utf-8"
    ) as stream:
        parallel_backtests = json.load(stream)
    with (serial_runner.run_root / "recall" / "backtest_summary.json").open(
        encoding="utf-8"
    ) as stream:
        serial_backtests = json.load(stream)
    assert parallel_backtests == serial_backtests


def test_merged_cap_before_model_and_stage_identity(pipeline_runner, monkeypatch):
    config = replace(pipeline_runner.config, selection_factor_scope="all", max_merged_candidates=1)
    runner = RecallPipelineRunner(config)
    other = RecallPipelineRunner(replace(config, max_merged_candidates=500))
    assert other.run_id == runner.run_id
    assert runner.config_fingerprints["stage2"] != other.config_fingerprints["stage2"]
    assert config.to_dict()["recall_pipeline"]["max_merged_candidates"] == 1
    runner.run_stage1()
    inputs = []

    def score(candidates):
        inputs.append(candidates)
        return dict.fromkeys(candidates, 1.0)

    monkeypatch.setattr(
        "backtest.recall_pipeline.pipeline.build_selection_model",
        lambda *_: SimpleNamespace(score=score),
    )
    runner.run_stage2()
    assert max(map(len, inputs)) == 1
    with (runner.run_root / "rank/daily_summary.csv").open(encoding="utf8") as stream:
        summaries = list(csv.DictReader(stream))
    assert any(int(row["merged_count"]) > 1 for row in summaries)
    for day, candidates in zip(runner._signal_dates(), inputs):
        sources = {}
        for factor in ("momentum_2", "reversal_2"):
            with runner._factor_day_path(factor, day).open(encoding="utf8") as stream:
                for row in csv.DictReader(stream):
                    if row["side"] == "long" and row["symbol"] in candidates:
                        sources.setdefault(row["symbol"], {})[factor] = float(row["score"])
        assert candidates == sources


def test_rank_default_and_example_keep_100(pipeline_runner):
    cfg = pipeline_runner.config
    assert RecallPipelineConfig(backtest=cfg.backtest, output_root=cfg.output_root).top_n == 100
    example = Path(__file__).resolve().parents[1] / "config" / "recall_pipeline.example.json"
    assert RecallPipelineConfig.from_json(example).top_n == 100
    assert cfg.top_n == 3  # Explicit experiment settings still override the default.


def test_merged_cap_defaults_and_validation(pipeline_runner):
    assert pipeline_runner.config.max_merged_candidates == 800
    for invalid in (0, -1, True, 2.5, "500", 801):
        with pytest.raises(ValueError, match="max_merged_candidates"):
            replace(pipeline_runner.config, max_merged_candidates=invalid).validate()


def test_stage2_can_explicitly_select_exploratory_factors(pipeline_runner):
    exploratory_config = replace(
        pipeline_runner.config,
        selection_factor_scope="exploratory",
    )
    exploratory_runner = RecallPipelineRunner(exploratory_config)
    exploratory_runner.run_stage1()

    stage2 = exploratory_runner.run_stage2()

    with (exploratory_runner.run_root / "rank" / "model.json").open(encoding="utf-8") as stream:
        selection_model = json.load(stream)
    assert [factor["name"] for factor in selection_model["input_factors"]] == ["reversal_2"]
    assert stage2["stage"] == "stage2"


def test_stage2_requires_a_factor_in_the_default_published_scope(pipeline_runner):
    exploratory_factors = []
    for specification in pipeline_runner.config.factors:
        factor = dict(specification)
        factor["status"] = "exploratory"
        factor.pop("version", None)
        factor.pop("release", None)
        exploratory_factors.append(factor)
    exploratory_config = replace(pipeline_runner.config, factors=exploratory_factors)
    exploratory_runner = RecallPipelineRunner(exploratory_config)
    exploratory_runner.run_stage1()

    with pytest.raises(ValueError, match="has no factors"):
        exploratory_runner.run_stage2()


def test_published_factor_requires_version_and_review_record(pipeline_runner):
    pipeline_runner.config.factors[0]["status"] = "published"
    pipeline_runner.config.factors[0].pop("version")
    pipeline_runner.config.factors[0].pop("release")

    with pytest.raises(ValueError, match="version"):
        pipeline_runner.config.validate()


def test_factor_without_lifecycle_status_defaults_to_exploratory(pipeline_runner):
    legacy_factor = {
        key: value
        for key, value in pipeline_runner.config.factors[0].items()
        if key not in {"status", "version", "release"}
    }
    migrated_config = replace(pipeline_runner.config, factors=[legacy_factor])

    migrated_config.validate()

    assert migrated_config.factor_status(legacy_factor) == "exploratory"


def test_git_provenance_records_commit_and_dirty_state(tmp_path, monkeypatch):
    from types import SimpleNamespace

    outputs = iter(("abc123\n", " M src/backtest/recall_pipeline/pipeline.py\n"))
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(stdout=next(outputs))

    monkeypatch.setattr("backtest.recall_pipeline.storage.subprocess.run", run)

    provenance = read_git_provenance(tmp_path)

    assert provenance == {"git_commit": "abc123", "git_worktree_dirty": True}
    assert all(call[1]["timeout"] == 3 for call in calls)
