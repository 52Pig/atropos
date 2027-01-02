import csv
import json

import pytest

from backtest.recall_pipeline.multi_route_metrics import (
    _comparison,
    _day,
    _freeze,
    compute,
)
from backtest.recall_pipeline.recall_dashboard import render, validate


def _write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_multi_route_metrics_supports_explicit_baselines_and_added_routes(tmp_path):
    run_root = tmp_path / "run"
    recall_root = run_root / "recall" / "holdings"
    candidates = {
        "momentum": [("000001", 1), ("000002", 2), ("000006", 3)],
        "r07a": [("000003", 1), ("000001", 2)],
        "r07b": [("000004", 1)],
    }
    for route, rows in candidates.items():
        _write_csv(
            recall_root / route / "20210104.csv",
            ["symbol", "rank", "side"],
            [{"symbol": symbol, "rank": rank, "side": "long"} for symbol, rank in rows],
        )
        _write_csv(
            recall_root / route / "20210105.csv",
            ["symbol", "rank", "side"],
            [],
        )
    (run_root / "recall" / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": "fixture-run",
                "configuration": {"backtest": {"start_date": "2021-01-04"}},
            }
        ),
        encoding="utf-8",
    )

    dataset_root = tmp_path / "targets"
    dataset_root.mkdir(parents=True)
    (dataset_root / "manifest.json").write_text(
        json.dumps({"dataset_version": "v2", "symbol_aliases": {"000006": "000001"}}),
        encoding="utf-8",
    )
    _write_csv(
        dataset_root / "labels" / "202101.csv",
        [
            "signal_date",
            "symbol",
            "security_id",
            "label_status",
            "recall_target",
            "forward_return_5d",
            "adv20",
        ],
        [
            {
                "signal_date": "2021-01-04",
                "symbol": symbol,
                "security_id": "000001" if symbol == "000006" else symbol,
                "label_status": "valid",
                "recall_target": str(target).lower(),
                "forward_return_5d": value,
                "adv20": 1 + float(value),
            }
            for symbol, target, value in (
                ("000001", True, "0.10"),
                ("000002", False, "-0.10"),
                ("000003", True, "0.20"),
                ("000004", False, "0.00"),
                ("000006", True, "0.10"),
            )
        ]
        + [
            {
                "signal_date": "2021-01-05",
                "symbol": "000005",
                "security_id": "000005",
                "label_status": "valid",
                "recall_target": "true",
                "forward_return_5d": "0.05",
            }
        ],
    )

    output_path = compute(
        run_root,
        tmp_path / "metrics.csv",
        cap=3,
        dataset_root=dataset_root,
        baseline_routes=("momentum",),
        added_routes=("r07a", "r07b"),
    )

    summaries = json.loads(output_path.with_suffix(".json").read_text(encoding="utf-8"))[
        "summaries"
    ]
    assert set(summaries) == {
        "baseline_only",
        "all_routes",
        "route_only_r07a",
        "route_only_r07b",
        "baseline_plus_r07a",
        "baseline_plus_r07b",
    }
    assert summaries["baseline_only"]["mean_candidates"] == pytest.approx(1)
    assert summaries["route_only_r07a"]["mean_candidates"] == pytest.approx(1)
    assert summaries["route_only_r07a"]["mean_precision"] == pytest.approx(1.0)
    assert summaries["route_only_r07a"]["mean_recall"] == pytest.approx(0.5)
    assert summaries["route_only_r07a"]["mean_f1"] == pytest.approx(0.5)
    assert summaries["baseline_plus_r07a"]["mean_candidates"] == pytest.approx(1.5)
    assert summaries["baseline_plus_r07a"]["mean_precision"] == pytest.approx(2 / 3)
    assert summaries["baseline_plus_r07a"]["mean_recall"] == pytest.approx(0.5)
    assert summaries["baseline_plus_r07a"]["mean_f1"] == pytest.approx(0.4)
    assert summaries["baseline_plus_r07a"]["mean_return_5d"] == pytest.approx(0.2 / 3)
    assert summaries["baseline_plus_r07a"]["hit_mean_return_5d"] == pytest.approx(0.15)
    assert summaries["baseline_plus_r07a"]["micro_hit_mean_return_5d"] == pytest.approx(0.15)
    assert summaries["baseline_plus_r07a"]["hit_return_observations"] == 2
    assert summaries["baseline_plus_r07a"]["max_drawdown"] == 0.0
    assert output_path.with_suffix(".html").is_file()
    report = output_path.with_suffix(".html").read_text(encoding="utf-8")
    assert 'lang="zh-CN"' in report
    assert "召回策略回测报告" in report
    assert "未来五日标签存在重叠" in report
    assert "recall_target=true候选五日" in report
    assert "recall_target=true收益观测数" in report
    assert "15.00%" in report
    assert "2</td>" in report
    assert "viewport" in report
    assert "https://" not in report
    metadata = json.loads(output_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["run_id"] == "fixture-run"
    assert metadata["dataset_version"] == "v2"
    assert "replace_actual_entrants" in metadata["random_f1_control"]
    reference = metadata["external"]["standard_dataset_all"]
    hits = metadata["external"]["standard_dataset_hits"]
    assert "标准数据集全股票池" in report
    assert "标准数据集命中池" in report
    assert reference["strategy_return_observations"] == 2
    assert reference["ic"] == pytest.approx(1.0)
    assert reference["rank_ic"] == pytest.approx(1.0)
    assert reference["ic_days"] == 1
    assert reference["icir"] is None
    assert reference["annual_return"] == pytest.approx((1.05 * 1.05) ** (252 / 10) - 1)
    assert hits["strategy_return_observations"] == 2
    assert hits["annual_return"] == pytest.approx((1.15 * 1.05) ** (252 / 10) - 1)
    assert metadata["external"]["momentum"]["annual_return"] == pytest.approx(0.0)
    independent_path = compute(
        run_root,
        tmp_path / "individual.csv",
        cap=3,
        dataset_root=dataset_root,
        baseline_routes=("momentum",),
        added_routes=("r07a", "r07b"),
        include_joint=False,
    )
    independent = json.loads(independent_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert "all_routes" not in independent["combinations"]
    assert set(independent["comparisons"]) == {"baseline_plus_r07a", "baseline_plus_r07b"}
    base = summaries["baseline_only"]
    assert (base["hits"], base["candidates"], base["targets"], base["pool"]) == (1, 2, 3, 5)
    assert summaries["all_routes"]["truncated"] == 1
    assert summaries["baseline_plus_r07a"]["micro_f1"] == pytest.approx(4 / 6)
    extra = metadata["comparisons"]["baseline_plus_r07a"]
    assert extra["random_expected_hits"] == 0.25
    assert extra["random_excess_hits"] == 0.25
    assert extra["random_expected_f1"] is not None
    assert extra["random_f1_advantage"] is not None
    assert extra["intervals"]["random_f1_advantage"]["observations"] == 2
    assert extra["rolling_windows"] == 0
    assert extra["rolling_positive_hit_window_fraction"] is None
    assert extra["fixed"]["net_hits"] is None
    metadata["factor_diagnostics"] = {
        "r22_f010_standardized": {
            "observations": 12345,
            "ic_days": 2,
            "rank_ic_days": 2,
            "ic": 0.0421,
            "rank_ic": 0.0184,
            "icir": 0.529,
            "rank_icir": 0.211,
        }
    }
    metadata["multiple_testing_exploratory"] = {
        "results": {
            "random_excess_recall": {
                "standardized": {
                    "r22_f010_standardized": {
                        "p_one_sided": 0.0005,
                        "holm_adjusted_p": 0.0015,
                    }
                }
            }
        }
    }
    metadata["f005"] = {"status": "not_evaluated", "reason": "total_mv unavailable"}
    metadata["research_limitations"] = ["PIT timestamp is unverified"]
    r22_report = render(metadata)
    assert all(
        f'id="{section}"' in r22_report
        for section in ("compare", "extra", "capacity", "years", "returns", "audit")
    )
    assert "R-22 因子诊断与多重检验" in r22_report
    assert "r22_f010_standardized" in r22_report
    assert "0.0421" in r22_report and "0.0184" in r22_report
    assert "0.529" in r22_report and "0.211" in r22_report
    assert "0.00050" in r22_report and "0.00150" in r22_report
    assert "total_mv unavailable" in r22_report
    assert "PIT timestamp is unverified" in r22_report

    metadata["run_id"] = "<script>alert(1)</script>"
    assert "&lt;script&gt;" in render(metadata)
    del metadata["summaries"]["baseline_only"]["micro_recall"]
    with pytest.raises(ValueError, match="micro_recall"):
        validate(metadata)

    for date in ("20210104", "20210105"):
        _write_csv(
            recall_root / "momentum" / f"{date}.csv",
            ["symbol", "rank", "side"],
            [dict(symbol="missing", rank=1, side="long")],
        )

    def rerun():
        compute(
            run_root,
            output_path,
            cap=1,
            dataset_root=dataset_root,
            baseline_routes=("momentum",),
            added_routes=("r07a",),
        )
        return json.loads(output_path.with_suffix(".json").read_text(encoding="utf-8"))

    summary = rerun()["summaries"]["baseline_plus_r07a"]
    assert summary["sent"] == 2 and summary["candidates"] == 0
    assert summary["mean_precision"] is None
    assert summary["max_drawdown"] is summary["cumulative_equal_weight_return"] is None
    labels = dataset_root / "labels" / "202101.csv"
    labels.write_text(
        labels.read_text(encoding="utf-8-sig").replace(",valid,", ",not_matured,"), encoding="utf-8"
    )
    empty = rerun()
    assert empty["effective_days"] == 0
    assert empty["summaries"]["baseline_only"]["mean_recall"] is None
    (recall_root / "r07a" / "20210104.csv").unlink()
    with pytest.raises(ValueError, match="misaligned"):
        rerun()


def test_joint_budget_and_rolling():
    row = _day(
        "2021-01-01",
        {"a": ["A", "B"], "b": ["C"]},
        ["a", "b"],
        ["a"],
        dict.fromkeys("ABC", None),
        {"C"},
        None,
        2,
    )
    assert row["displaced"] == row["new_hits"] == row["net_hits"] == 1
    result = _comparison([row] * 252, 10)
    assert result["intervals"]["fixed_delta"]["lower_95"] == 1
    assert result["weakest"]["random_excess_recall"] == 0
    assert len(result["windows"]) == 1
    assert result["rolling_windows"] == 1
    assert result["rolling_positive_hit_window_fraction"] == 0


def test_random_f1_uses_same_capacity_and_retained_baseline_candidates():
    result = _day(
        "2021-01-04",
        {"baseline": ["000001", "000002"], "added": ["000003", "000001"]},
        order=("baseline", "added"),
        base=("baseline",),
        valid={
            "000001": 0.10,
            "000002": 0.10,
            "000003": -0.10,
            "000004": 0.10,
        },
        targets={"000001", "000002", "000004"},
        pool_return=0.0,
        cap=2,
    )

    assert result["displaced"] == 1
    assert result["random_sample_count"] == 1
    assert result["random_expected_hits"] == pytest.approx(0.5)
    assert result["random_expected_f1"] == pytest.approx(0.6)
    assert result["random_f1_advantage"] == pytest.approx(-0.2)


def test_top150_survives_freeze_and_combination(tmp_path):
    path = tmp_path / "holdings" / "test" / "20210104.csv"
    path.parent.mkdir(parents=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "rank", "side"])
        w.writerows((str(i), i, "long") for i in range(1, 152))
    for k in (100, 150):
        lists = _freeze(tmp_path, ["test"], {}, k)[0]["2021-01-04"]
        row = _day("", lists, ["test"], ["base"], {"150": 0.05}, {"150"}, 0.05, 800)
        assert row["sent"] == k
        assert row["hits"] == int(k == 150)
