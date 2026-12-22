import csv
import hashlib
import json
import shutil
from datetime import date
from pathlib import Path

import pytest

from recall.recall_r21_same_month_limit_up import R21SameMonthLimitUp, ROUTE_NAME, ROUTE_VERSION


def _write_candidate_run(root: Path, day: date) -> Path:
    run = root / f"{day:%Y%m%d}_test"
    holdings = run / "recall" / "holdings" / ROUTE_NAME / f"{day:%Y%m%d}.csv"
    holdings.parent.mkdir(parents=True)
    with holdings.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "date",
                "symbol",
                "factor",
                "factor_status",
                "factor_version",
                "score",
                "rank",
                "side",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "date": day.isoformat(),
                "symbol": "000001",
                "factor": ROUTE_NAME,
                "factor_status": "exploratory",
                "factor_version": ROUTE_VERSION,
                "score": "3",
                "rank": 1,
                "side": "long",
            }
        )
        writer.writerow(
            {
                "date": day.isoformat(),
                "symbol": "000002",
                "factor": ROUTE_NAME,
                "factor_status": "exploratory",
                "factor_version": ROUTE_VERSION,
                "score": "2",
                "rank": 2,
                "side": "long",
            }
        )
    manifest = {
        "status": "complete",
        "route_version": ROUTE_VERSION,
        "outputs": {
            f"holdings/{ROUTE_NAME}/{day:%Y%m%d}.csv": hashlib.sha256(
                holdings.read_bytes()
            ).hexdigest()
        },
    }
    (run / "recall" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return run


def test_r21_published_adapter_reads_frozen_candidates_and_filters_universe(tmp_path):
    day = date(2026, 12, 22)
    _write_candidate_run(tmp_path, day)
    factor = R21SameMonthLimitUp([str(tmp_path)])

    scores = factor.compute(["000001"], day, data_source=None)

    assert factor.name == ROUTE_NAME
    assert scores == {"000001": 3.0}


def test_r21_published_adapter_rejects_tampered_candidate_file(tmp_path):
    day = date(2026, 12, 22)
    run = _write_candidate_run(tmp_path, day)
    candidate = run / "recall" / "holdings" / ROUTE_NAME / f"{day:%Y%m%d}.csv"
    candidate.write_text("tampered", encoding="utf-8")

    factor = R21SameMonthLimitUp([str(tmp_path)])

    with pytest.raises(ValueError, match="checksum mismatch"):
        factor.compute(["000001"], day, data_source=None)


def test_r21_published_adapter_requires_a_candidate_for_each_signal_day(tmp_path):
    factor = R21SameMonthLimitUp([str(tmp_path)])

    with pytest.raises(FileNotFoundError, match="No complete R-21"):
        factor.compute(["000001"], date(2026, 12, 22), data_source=None)


def test_r21_adapter_reads_a_historical_multi_day_run_root(tmp_path):
    day = date(2025, 12, 24)
    source_run = _write_candidate_run(tmp_path / "source", day)
    historical_run = tmp_path / "historical_run"
    shutil.copytree(source_run, historical_run)
    factor = R21SameMonthLimitUp([str(tmp_path / "empty"), str(historical_run)])

    scores = factor.compute(["000001", "000002"], day, data_source=None)

    assert scores == {"000001": 3.0, "000002": 2.0}
