import json
from pathlib import Path
import pytest
from backtest.recall_pipeline.route_review import _rows, _validate_baseline
from backtest.recall_pipeline.incremental_evaluation import (
    NATURAL_FIELDS,
    FIXED_FIELDS,
    YEAR_FIELDS,
    ROLLING_FIELDS,
    EVENT_CLUSTER_FIELDS,
)


def test_published_baseline_required():
    cfg = {
        "recall_pipeline": {
            "factors": [{"name": n, "status": "published"} for n in ("momentum", "ols")]
        }
    }
    manifest = {
        "methodology": {"explicit_baseline_routes": ["momentum"]},
        "selected_strategies": ["new"],
    }
    with pytest.raises(ValueError, match="ols"):
        _validate_baseline(cfg, manifest)
    manifest["methodology"]["explicit_baseline_routes"].append("ols")
    assert _validate_baseline(cfg, manifest) == ["momentum", "ols"]


def test_review_columns(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("b,a\n1,2\n")
    with pytest.raises(ValueError, match="expected columns"):
        list(_rows(p, ["a", "b"]))


def test_review_schema_matches_evaluator():
    base = Path(__file__).resolve().parents[1]
    tables = json.loads((base / "config/recall_report_v1_7.json").read_text())
    table_names = (
        "natural_increment_daily",
        "fixed_budget_daily",
        "annual_stability",
        "rolling_stability",
        "event_cluster_stability",
    )
    expected_columns = (
        NATURAL_FIELDS,
        FIXED_FIELDS,
        YEAR_FIELDS,
        ROLLING_FIELDS,
        EVENT_CLUSTER_FIELDS,
    )
    assert len(table_names) == len(expected_columns)
    for name, cols in zip(table_names, expected_columns):
        assert tables[name + ".csv"] == list(cols)
    doc = (base / "docs/RECALL_EVALUATION.md").read_text(encoding="utf-8")
    for fields in tables.values():
        assert ",".join(fields) in doc
