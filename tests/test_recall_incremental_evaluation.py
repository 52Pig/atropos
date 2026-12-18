import csv
import hashlib
import json

import pytest

from backtest.recall_pipeline.incremental_evaluation import (
    _comparison_specs,
    evaluate_incremental_recall,
    _comparison_summary,
    _load_daily_targets,
    _natural_row,
    _fixed_row,
    _event_cluster_rows,
    _rolling_rows,
    block_bootstrap_mean_interval,
    round_robin_candidates,
)


def test_round_robin_candidates_is_stable_and_deduplicates_symbols():
    candidates = {
        "a": ["000001", "000003"],
        "b": ["000001", "000002"],
    }

    assert round_robin_candidates(candidates, ("a", "b"), 3) == [
        "000001",
        "000003",
        "000002",
    ]


def test_single_route_comparison_has_no_empty_selected_baseline():
    comparisons = _comparison_specs(
        ("intraday_amount_concentration_shift",),
        ("intraday_amount_concentration_shift", "momentum_60_skip_1"),
        (500,),
    )
    assert len(comparisons) == 1
    assert comparisons[0]["baseline_routes"] == ("momentum_60_skip_1",)
    assert comparisons[0]["added_routes"] == ("intraday_amount_concentration_shift",)
    assert comparisons[0]["master_routes"] == (
        "intraday_amount_concentration_shift",
        "momentum_60_skip_1",
    )


def test_explicit_baseline_compares_each_route_and_the_selected_group():
    comparisons = _comparison_specs(
        ("A", "B"),
        ("A", "B", "momentum"),
        (100, 500),
        baseline_routes=("momentum",),
    )

    assert [row["comparison"] for row in comparisons] == [
        "A_vs_baseline_momentum",
        "B_vs_baseline_momentum",
        "selected_2_vs_baseline_momentum",
    ]
    assert all(row["baseline_routes"] == ("momentum",) for row in comparisons)
    assert comparisons[-1]["added_routes"] == ("A", "B")


def test_natural_increment_counts_only_new_target_hits():
    candidates = {
        "momentum": ["A", "B"],
        "reversal": ["B", "C"],
    }

    row = _natural_row(
        "reversal_vs_momentum",
        "test",
        "2021-01-04",
        candidates,
        {"B", "C"},
        2,
        ("momentum",),
        ("reversal",),
        {"A", "B", "C", "D"},
    )

    assert row["baseline_hits"] == 1
    assert row["augmented_hits"] == 2
    assert row["unique_candidates_added"] == 1
    assert row["unique_target_hits_added"] == 1
    assert row["incremental_recall"] == 0.5
    assert row["random_sample_count"] == 1
    assert row["random_pool_count"] == 2
    assert row["random_pool_target_count"] == 1
    assert row["random_expected_hits"] == 0.5
    assert row["random_expected_recall_increment"] == 0.25
    assert row["random_excess_hits"] == 0.5
    assert row["random_excess_recall"] == 0.25
    assert row["unique_precision"] == 1
    assert row["unique_lift"] == 2
    assert row["repeated_hits"] == 1
    assert row["augmented_precision"] == 2 / 3


def test_replacement_metrics_keep_unknowns_in_slots():
    row = _fixed_row(
        "new",
        "all",
        2,
        "2021-01-04",
        {"a": ["X", "B"], "b": ["C"]},
        {"B", "C"},
        2,
        ("a", "b"),
        ("a",),
        ("b",),
        {"B", "C"},
    )
    assert row["augmented_candidate_count"] == 2
    assert row["augmented_evaluable"] == 1
    assert row["augmented_precision"] == 1
    assert row["new_hits"] == row["displaced_hits"] == 1
    assert row["delta_recall"] == 0


def test_block_bootstrap_interval_is_reproducible():
    values = [-0.02, 0.01, 0.03, -0.01] * 10

    first = block_bootstrap_mean_interval(values, block_length=4, iterations=250, seed=37)
    second = block_bootstrap_mean_interval(values, block_length=4, iterations=250, seed=37)

    assert first == second
    assert first["observations"] == len(values)
    assert first["lower_95"] <= first["mean"] <= first["upper_95"]


def test_rolling_stability_uses_consecutive_mature_signal_dates():
    rows = [
        {
            "comparison": "A_vs_base",
            "scope": "baseline_routes",
            "signal_date": f"2021-01-0{index + 1}",
            "incremental_recall": delta,
            "random_excess_recall": random_delta,
            "unique_target_hits_added": index,
        }
        for index, (delta, random_delta) in enumerate(
            ((0.1, 0.02), (0.0, -0.01), (-0.1, 0.0), (0.2, 0.03))
        )
    ]

    rolling = _rolling_rows(rows, [], window_length=3)

    assert len(rolling) == 2
    assert rolling[0]["window_start"] == "2021-01-01"
    assert rolling[0]["window_end"] == "2021-01-03"
    assert rolling[0]["mean_delta_recall"] == 0.0
    assert rolling[0]["positive_delta_day_fraction"] == 1 / 3
    assert rolling[1]["mean_delta_recall"] == pytest.approx(1 / 30)


def test_event_cluster_stability_removes_pressure_window_without_parameter_selection(tmp_path):
    clusters_path = tmp_path / "pressure_event_clusters.csv"
    clusters_path.write_text(
        "cluster_id,start_date,end_date\npressure_001,2021-01-02,2021-01-03\n",
        encoding="utf-8",
    )
    rows = [
        {
            "comparison": "A_vs_base",
            "scope": "baseline_routes",
            "signal_date": f"2021-01-0{index + 1}",
            "incremental_recall": delta,
            "random_excess_recall": random_delta,
            "unique_target_hits_added": hits,
        }
        for index, (delta, random_delta, hits) in enumerate(
            ((0.1, 0.02, 1), (0.0, 0.0, 0), (-0.1, -0.01, 1), (0.2, 0.03, 2))
        )
    ]

    result = _event_cluster_rows(rows, clusters_path)

    assert len(result) == 1
    assert result[0]["cluster_signal_days"] == 2
    assert result[0]["cluster_unique_target_hits"] == 1
    assert result[0]["leave_cluster_out_mean_incremental_recall"] == pytest.approx(0.15)
    assert result[0]["incremental_recall_change"] == pytest.approx(0.1)
    assert result[0]["leave_cluster_out_random_recall_advantage"] == pytest.approx(0.025)


def test_fixed_budget_primary_summary_requires_both_sides_to_fill_budget():
    rows = [
        {
            "delta_recall": 0.1,
            "baseline_fill_rate": 1.0,
            "augmented_fill_rate": 1.0,
            "net_target_hits": 1,
        },
        {
            "delta_recall": 0.5,
            "baseline_fill_rate": 0.7,
            "augmented_fill_rate": 1.0,
            "net_target_hits": 5,
        },
    ]

    summary = _comparison_summary(
        rows,
        delta_field="delta_recall",
        block_length=20,
        bootstrap_iterations=20,
        random_seed=1,
    )

    assert summary["observations"] == 1
    assert summary["mean"] == 0.1
    assert summary["all_paired_observations"] == 2
    assert summary["all_paired_mean"] == 0.3
    assert summary["underfilled_paired_days"] == 1


def test_daily_target_count_is_distinct_from_valid_universe_size(tmp_path):
    label_root = tmp_path / "labels"
    label_root.mkdir()
    label_path = label_root / "202101.csv"
    label_path.write_text(
        "signal_date,symbol,label_status,recall_target\n"
        "2021-01-04,000001,valid,true\n"
        "2021-01-04,000002,valid,false\n"
        "2021-01-04,000003,valid,false\n",
        encoding="utf-8",
    )
    summary_path = tmp_path / "daily_summary.csv"
    summary_path.write_text(
        "signal_date,valid_labels,recall_target_count\n2021-01-04,3,1\n",
        encoding="utf-8",
    )
    manifest = {
        "outputs": {
            "daily_summary.csv": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            "labels/202101.csv": hashlib.sha256(label_path.read_bytes()).hexdigest(),
        }
    }

    targets, valid_counts, target_counts, _ = _load_daily_targets(tmp_path, manifest, {"20210104"})

    assert valid_counts["2021-01-04"] == 3
    assert target_counts["2021-01-04"] == 1
    assert targets["2021-01-04"] == {"000001"}


def test_evaluation_keeps_underfilled_500_and_natural_quality(tmp_path):
    recall = tmp_path / "run" / "recall"
    labels = tmp_path / "dataset"

    def artifact(root, relative, text):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf8")
        return {relative: hashlib.sha256(path.read_bytes()).hexdigest()}

    outputs = artifact(
        labels,
        "daily_summary.csv",
        "signal_date,valid_labels,recall_target_count\n2021-01-04,3,1\n",
    )
    outputs.update(
        artifact(
            labels,
            "labels/202101.csv",
            "signal_date,symbol,label_status,recall_target\n2021-01-04,A,valid,true\n2021-01-04,B,valid,false\n2021-01-04,C,valid,false\n",
        )
    )
    artifact(labels, "manifest.json", json.dumps(dict(dataset_version="v2", outputs=outputs)))
    outputs = {}
    for route in "ABC":
        outputs.update(
            artifact(
                recall, f"holdings/{route}/20210104.csv", f"side,rank,symbol\nlong,1,{route}\n"
            )
        )
    artifact(recall, "factor_catalog.json", json.dumps([dict(name=n) for n in "ABC"]))
    artifact(
        recall,
        "manifest.json",
        json.dumps(dict(stage="stage1", status="complete", run_id="test", outputs=outputs)),
    )
    result = evaluate_incremental_recall(recall, labels, strategies=("A", "B", "C"))
    rows = json.loads((result / "summary.json").read_text(encoding="utf8"))["summary"]
    natural = next(
        row for row in rows if row["comparison"] == "A_vs_other_selected" and row["budget"] is None
    )
    assert natural["mean_unique_precision"] == 1
    assert natural["mean_augmented_precision"] == 1 / 3
    assert natural["mean_random_sample_count"] == 1
    assert natural["mean_random_expected_hits"] == 1
    assert natural["mean_random_hit_advantage"] == 0
    assert natural["mean_random_expected_recall_increment"] == 1
    assert natural["mean_random_recall_advantage"] == 0
    assert "等数量随机扩容对照" in (result / "report.html").read_text(encoding="utf-8")
    daily_rows = list(
        csv.DictReader((result / "natural_increment_daily.csv").open(encoding="utf-8"))
    )
    daily = next(row for row in daily_rows if row["comparison"] == "A_vs_other_selected")
    assert float(daily["random_expected_hits"]) == 1
    assert float(daily["random_excess_hits"]) == 0
    fixed = next(
        row
        for row in rows
        if row["comparison"] == "A_vs_other_selected" and row.get("budget") == 500
    )
    assert fixed["observations"] == 0 and fixed["mean"] is None
    assert fixed["all_paired_mean"] == 1
    assert fixed["mean_augmented_fill_rate"] == 3 / 500
