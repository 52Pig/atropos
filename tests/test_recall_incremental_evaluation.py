import hashlib
import json

from backtest.recall_pipeline.incremental_evaluation import (
    evaluate_incremental_recall,
    _comparison_summary,
    _load_daily_targets,
    _natural_row,
    _fixed_row,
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
    fixed = next(
        row
        for row in rows
        if row["comparison"] == "A_vs_other_selected" and row.get("budget") == 500
    )
    assert fixed["observations"] == 0 and fixed["mean"] is None
    assert fixed["all_paired_mean"] == 1
    assert fixed["mean_augmented_fill_rate"] == 3 / 500
