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


def test_direct_r21_d_uses_only_other_months_of_previous_year():
    from recall.recall_r21_same_month_limit_up import rank_variants

    prior = [{"date": date(2023, 3, 1)}]
    events = {
        (2023, 3): {"000001": prior, "000002": prior, "000003": prior},
        (2023, 5): {"000001": [{"date": date(2023, 5, 1)}]},
        (2024, 8): {"000002": [{"date": date(2024, 8, 1)}]},
    }
    rows = rank_variants(events, date(2024, 5, 6), lambda s: s != "000003")
    assert rows[-1] == [("000002", 1.0, date(2023, 3, 1))]


def test_daily_warmup_checks_calendar_reference_st_and_suspensions():
    from recall.recall_r21_same_month_limit_up import prior_year_daily_events

    days = [date(1999, 1, i) for i in range(4, 9)] + [date(1999, 1, i) for i in range(11, 15)]
    rows = [[d.isoformat(), "sz.000001", "11.06", "10.05", "1", "0", "100"] for d in days]
    rows[5][5] = "1"
    rows[6][4] = "0"
    rows[7][2] = "11.05"
    events = prior_year_daily_events("000001", 2000, rows, days, days[0])
    assert [e["date"] for e in events] == [days[-1]]
    with pytest.raises(ValueError, match="prior-year dates"):
        prior_year_daily_events("000001", 2000, rows[1:], days, days[0])
    rows[-1][6] = "0"
    assert not prior_year_daily_events("000001", 2000, rows, days, days[0])
    rows[-1][0] = "2000-01-04"
    with pytest.raises(ValueError, match="prior-year dates"):
        prior_year_daily_events("000001", 2000, rows, days, days[0])
