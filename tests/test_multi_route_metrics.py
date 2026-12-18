import csv
import json

import pytest

from backtest.recall_pipeline.multi_route_metrics import compute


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
        ],
        [
            {
                "signal_date": "2021-01-04",
                "symbol": symbol,
                "security_id": "000001" if symbol == "000006" else symbol,
                "label_status": "valid",
                "recall_target": str(target).lower(),
                "forward_return_5d": value,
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
    assert summaries["baseline_plus_r07a"]["max_drawdown"] == 0.0
    assert output_path.with_suffix(".html").is_file()
    metadata = json.loads(output_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["run_id"] == "fixture-run"
    assert metadata["dataset_version"] == "v2"
