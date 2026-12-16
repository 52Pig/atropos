import hashlib

from backtest.recall_pipeline.incremental_evaluation import (
    _comparison_summary,
    _load_daily_targets,
    _natural_row,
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
    )

    assert row["baseline_hits"] == 1
    assert row["augmented_hits"] == 2
    assert row["unique_candidates_added"] == 1
    assert row["unique_target_hits_added"] == 1
    assert row["incremental_recall"] == 0.5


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
