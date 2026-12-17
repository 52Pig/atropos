import csv
import hashlib
import json
import math

import pytest

from backtest.recall_pipeline.intraday_concentration_research import _cohort_evaluations
from recall.recall_intraday_concentration import (
    EXPECTED_SLOTS,
    HISTORY_SESSIONS,
    compute_amount_concentration,
    concentration_shift_score,
)


def _minute_rows(amounts):
    rows = []
    for minute, amount in zip(EXPECTED_SLOTS, amounts):
        rows.append([f"20250102{minute}00", 1, 1, 1, 1, 1, amount, 0, 0, 0, 0])
    rows.extend(
        [
            ["20250102145700", 1, 1, 1, 1, 1, 50, 0, 0, 0, 0],
            ["20250102145800", 1, 1, 1, 1, 1, 50, 0, 0, 0, 0],
            ["20250102145900", 1, 1, 1, 1, 1, 50, 0, 0, 0, 0],
            ["20250102150000", 1, 1, 1, 1, 1, 50, 0, 0, 0, 0],
        ]
    )
    return rows


def test_uniform_amount_is_low_concentration_and_excludes_auction():
    metrics, reason = compute_amount_concentration(
        _minute_rows([1.0] * len(EXPECTED_SLOTS)), signal_date="20250102"
    )

    assert reason is None
    assert metrics["hhi"] == pytest.approx(1 / 236)
    assert metrics["effective_minutes"] == pytest.approx(236)
    assert metrics["total_amount"] == 236
    assert metrics["full_day_amount"] == 436


def test_concentrated_amount_has_higher_hhi_and_tracks_peak_time():
    amounts = [1.0] * len(EXPECTED_SLOTS)
    amounts[0] = 100.0
    metrics, reason = compute_amount_concentration(_minute_rows(amounts), signal_date="20250102")

    assert reason is None
    assert metrics["hhi"] > 1 / 236
    assert metrics["peak_minute"] == "0931"
    assert metrics["closing_period_peak"] == 0.0
    assert metrics["top_five_minute_share"] > metrics["peak_minute_share"]


def test_zero_amount_minutes_are_valid_but_negative_amount_is_not():
    rows = _minute_rows([0.0] * len(EXPECTED_SLOTS))
    rows[0][6] = 1.0
    metrics, reason = compute_amount_concentration(rows, signal_date="20250102")
    assert reason is None
    assert metrics["positive_amount_minutes"] == 1
    assert metrics["hhi"] == pytest.approx(1.0)

    rows[1][6] = -1.0
    metrics, reason = compute_amount_concentration(rows, signal_date="20250102")
    assert metrics is None
    assert reason == "invalid_minute_amount"


@pytest.mark.parametrize(
    ("mutate", "expected_reason"),
    [
        (lambda rows: rows.pop(0), "unexpected_daily_minute_count"),
        (
            lambda rows: rows.__setitem__(1, list(rows[0])),
            "duplicate_continuous_minute",
        ),
    ],
)
def test_incomplete_or_duplicate_continuous_minutes_are_rejected(mutate, expected_reason):
    rows = _minute_rows([1.0] * len(EXPECTED_SLOTS))
    mutate(rows)

    metrics, reason = compute_amount_concentration(rows, signal_date="20250102")

    assert metrics is None
    assert reason == expected_reason


def test_concentration_score_uses_only_twenty_prior_observations():
    prior = [0.01] * HISTORY_SESSIONS

    assert concentration_shift_score(0.02, prior) == pytest.approx(math.log(2))
    assert concentration_shift_score(0.01, prior) == pytest.approx(0.0)
    assert concentration_shift_score(0.02, prior[:-1]) is None


def test_cohort_evaluation_reports_amount_and_peak_time_subgroups(tmp_path):
    dataset_root = tmp_path / "dataset"
    labels_dir = dataset_root / "labels"
    labels_dir.mkdir(parents=True)
    label_path = labels_dir / "202501.csv"
    with label_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "signal_date",
                "symbol",
                "security_id",
                "label_status",
                "recall_target",
                "rank_target",
                "forward_return_5d",
            ],
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "signal_date": "2025-01-02",
                    "symbol": f"00000{index}",
                    "security_id": f"00000{index}",
                    "label_status": "valid",
                    "recall_target": str(index < 2).lower(),
                    "rank_target": str(index == 0).lower(),
                    "forward_return_5d": "0.05" if index == 0 else "0.01",
                }
                for index in range(4)
            ]
        )
    label_hash = hashlib.sha256(label_path.read_bytes()).hexdigest()
    (dataset_root / "manifest.json").write_text(
        json.dumps({"outputs": {"labels/202501.csv": label_hash}}), encoding="utf-8"
    )

    candidates = [
        {
            "symbol": f"00000{index}",
            "daily_amount_activity_ratio": ratio,
            "peak_minute": peak,
        }
        for index, (ratio, peak) in enumerate(
            [(0.4, "0931"), (0.7, "1430"), (1.5, "0931"), (3.0, "1430")]
        )
    ]

    daily, summaries = _cohort_evaluations(dataset_root, {"2025-01-02": candidates}, "test-run")

    by_cohort = {row["cohort"]: row for row in daily}
    summary_by_cohort = {row["strategy"]: row for row in summaries}
    assert by_cohort["activity_lt_0_5"]["recall_target_hits"] == 1
    assert by_cohort["activity_0_5_to_1"]["recall_target_hits"] == 1
    assert by_cohort["non_tail_peak"]["candidate_count"] == 2
    assert by_cohort["tail_peak"]["candidate_count"] == 2
    assert summary_by_cohort["non_tail_peak"]["run_id"] == "test-run"
