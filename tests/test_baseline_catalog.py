import hashlib
import json
from datetime import date

import pytest

from backtest.recall_pipeline.baseline_catalog import (
    BaselineCatalogError,
    validate_baseline_catalog,
)


def _write_catalog(root, status="published"):
    route_root = root / "routes" / "momentum"
    holdings = route_root / "holdings"
    holdings.mkdir(parents=True)
    candidate = holdings / "20210104.csv"
    candidate.write_text(
        "date,symbol,score,rank,side\n2021-01-04,000001,1,1,long\n", encoding="utf-8"
    )
    (route_root / "route_manifest.json").write_text(
        json.dumps(
            {
                "route_name": "momentum",
                "route_version": "1.0.0",
                "status": status,
                "files": {"20210104.csv": hashlib.sha256(candidate.read_bytes()).hexdigest()},
            }
        ),
        encoding="utf-8",
    )
    (root / "catalog.json").write_text(
        json.dumps({"routes": {"momentum": {"path": "routes/momentum"}}}), encoding="utf-8"
    )


def test_validate_baseline_catalog_checks_each_route(tmp_path):
    _write_catalog(tmp_path)
    result = validate_baseline_catalog(
        tmp_path,
        date(2021, 1, 4),
        date(2021, 1, 4),
        [{"name": "momentum", "status": "published", "version": "1.0.0"}],
    )
    assert result["status"] == "validated"
    assert result["routes"]["momentum"]["signal_days"] == 1


def test_missing_published_route_is_reported_without_recompute(tmp_path):
    (tmp_path / "catalog.json").write_text(json.dumps({"routes": {}}), encoding="utf-8")
    with pytest.raises(BaselineCatalogError, match="momentum"):
        validate_baseline_catalog(
            tmp_path,
            date(2021, 1, 4),
            date(2021, 1, 4),
            [{"name": "momentum", "status": "published", "version": "1.0.0"}],
        )
