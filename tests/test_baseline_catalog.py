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


def test_catalog_subperiod_checks_requested_hash_and_full_count(tmp_path):
    _write_catalog(tmp_path)
    path = tmp_path / "routes/momentum/route_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"]["20210105.csv"] = "bad"
    manifest["signal_days"] = 2
    path.write_text(json.dumps(manifest))
    factors = [{"name": "momentum", "status": "published"}]
    day = date(2021, 1, 4)
    result = validate_baseline_catalog(tmp_path, day, day, factors)
    assert result["routes"]["momentum"]["signal_days"] == 1
    with pytest.raises(BaselineCatalogError, match="missing 20210105"):
        validate_baseline_catalog(tmp_path, day, date(2021, 1, 5), factors)
    with pytest.raises(BaselineCatalogError, match="no signal dates"):
        validate_baseline_catalog(tmp_path, date(2022, 1, 1), date(2022, 12, 31), factors)
    manifest["signal_days"] = 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(BaselineCatalogError, match="signal_days mismatch"):
        validate_baseline_catalog(tmp_path, day, day, factors)


def test_catalog_rejects_date_missing_from_all_routes(tmp_path):
    _write_catalog(tmp_path)
    (tmp_path / "source_manifest.json").write_text(
        json.dumps({"files": {"20210104": {}, "20210105": {}}})
    )
    with pytest.raises(BaselineCatalogError, match="expected baseline signal dates"):
        validate_baseline_catalog(
            tmp_path,
            date(2021, 1, 4),
            date(2021, 1, 5),
            [{"name": "momentum", "status": "published"}],
        )
