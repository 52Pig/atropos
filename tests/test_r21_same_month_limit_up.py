from datetime import date
from decimal import Decimal
import gzip
import json
from pathlib import Path

import pytest

from backtest.recall_pipeline.r21_same_month_limit_up import (
    _board_ratio,
    _event_row,
    _limit_price,
    _st_status_on,
    _capture_shadow_snapshot,
)
from backtest.recall_pipeline.r21_shadow import _append_current_status, _has_success_log, run_shadow


def test_board_ratios_cover_registered_markets():
    ordinary = date(2019, 1, 2)
    assert _board_ratio("000001", ordinary)[1] == Decimal("0.10")
    assert _board_ratio("688001", ordinary)[1] == Decimal("0.20")
    assert _board_ratio("300001", ordinary)[1] == Decimal("0.10")
    assert _board_ratio("300001", date(2020, 8, 24))[1] == Decimal("0.20")
    assert _board_ratio("830001", date(2021, 11, 12))[1] == Decimal("0.10")
    assert _board_ratio("830001", date(2021, 11, 15))[1] == Decimal("0.30")


def test_limit_price_uses_half_up_cent_rounding():
    assert _limit_price(10.005, Decimal("0.10")) == 11.01
    assert _limit_price(10.00, Decimal("0.20")) == 12.00


def test_first_listing_day_is_a_separate_boundary_value():
    first = date(2021, 1, 4)
    info = {
        "trade_date": "20210104",
        "adjustment_weight": 1.0,
        "post_close": {"pre_close": 10.0, "bar_close": 11.0, "bar_high": 11.0},
    }
    rows = [["20210104150000", 10.0, 11.0, 11.0, 10.0]]
    assert _event_row("000001", info, rows, first, 0, {}) is None


def test_st_event_and_first_five_listing_sessions_are_excluded():
    day = date(2021, 1, 12)
    info = {
        "trade_date": "20210112",
        "adjustment_weight": 1.0,
        "post_close": {"pre_close": 10.0, "bar_close": 11.0, "bar_high": 11.0},
    }
    rows = [["20210112150000", 10.0, 11.0, 11.0, 10.0]]
    st_timeline = {"000001": [(date(2021, 1, 1), False), (date(2021, 1, 11), True)]}
    assert _event_row("000001", info, rows, day, 8, st_timeline) is None
    assert _event_row("000001", info, rows, day, 4, {}) is None


def test_limit_up_compares_minute_prices_and_pre_close_in_same_raw_basis():
    day = date(2021, 1, 12)
    info = {
        "trade_date": "20210112",
        "adjustment_weight": 10.0,
        "post_close": {"pre_close": 110.0, "bar_close": 121.0, "bar_high": 121.0},
    }
    rows = [[f"20210112{931 + index:04d}00", 120.0, 121.0, 121.0, 120.0] for index in range(99)]
    rows.append(["20210112150000", 120.0, 121.0, 121.0, 120.0])
    timeline = {"000001": [(date(2021, 1, 1), False)]}

    event = _event_row("000001", info, rows, day, 8, timeline)

    assert event is not None
    assert event["pre_close"] == pytest.approx(11.0)
    assert event["close"] == pytest.approx(12.1)
    assert event["limit_up_price"] == 12.1


def test_unknown_st_status_does_not_create_a_trigger():
    day = date(2021, 1, 12)
    info = {"post_close": {"pre_close": 10.0, "bar_close": 11.0, "bar_high": 11.0}}
    rows = [["20210112093100", 10.0, 11.0, 11.0, 10.0]]
    assert _st_status_on({}, "000001", day) is None
    assert _event_row("000001", info, rows, day, 8, {}) is None


def test_shadow_snapshot_copies_inputs_and_refuses_to_replace(tmp_path):
    input_root = tmp_path / "input"
    minute = input_root / "2026" / "hs_quant_base_20260102.json"
    minute.parent.mkdir(parents=True)
    minute.write_text('{"000001":{}}\n', encoding="utf-8")
    status = tmp_path / "point_in_time_status.csv"
    status.write_text("symbol,date,is_st\n000001,2026-01-02,false\n", encoding="utf-8")
    calendar = tmp_path / "calendar.jsonl.gz"
    with gzip.open(calendar, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps({"data": {"datetime": "2026-01-02 00:00:00"}}) + "\n")
    references = tmp_path / "references"
    stock_basic = references / "stock_basic"
    stock_basic.mkdir(parents=True)
    listing = stock_basic / "one.json.gz"
    with gzip.open(listing, "wt", encoding="utf-8") as stream:
        json.dump(
            {
                "response": {
                    "data": {"fields": ["symbol", "list_date"], "items": [["000001", "19910403"]]}
                }
            },
            stream,
        )

    snapshot = _capture_shadow_snapshot(
        date(2026, 1, 2),
        minute,
        references,
        status,
        calendar,
        tmp_path / "snapshots",
        "2026-01-02T07:10:00+08:00",
        "upstream_receive_log",
    )

    assert snapshot["input_available_at_utc"] == "2026-01-01T23:10:00+00:00"
    assert snapshot["availability_evidence"] == "upstream_receive_log"
    assert snapshot["immutable_after_creation"] is True
    assert len(snapshot["files"]) == 4
    for item in snapshot["files"]:
        saved = Path(snapshot["snapshot_dir"]) / item["snapshot_path"]
        assert saved.is_file()
        assert saved.stat().st_size == item["size_bytes"]
    with pytest.raises(FileExistsError, match="cannot be replaced"):
        _capture_shadow_snapshot(
            date(2026, 1, 2),
            minute,
            references,
            status,
            calendar,
            tmp_path / "snapshots",
            "2026-01-02T07:10:00+08:00",
            "upstream_receive_log",
        )


def test_shadow_status_appends_only_changed_current_states(tmp_path):
    status = tmp_path / "status.csv"
    status.write_text(
        "symbol,date,is_st\n000001,2026-01-01,false\n000002,2026-01-01,true\n", encoding="utf-8"
    )
    partition = tmp_path / "hs_quant_base_20260102.json"
    partition.write_text(
        '{"000001":{"i":{"name":"普通公司"}},"000002":{"i":{"name":"普通公司"}},"000003":{"i":{"name":"*ST风险"}}}\n',
        encoding="utf-8",
    )

    added = _append_current_status(status, partition, date(2026, 1, 2))

    assert added == 2
    rows = status.read_text(encoding="utf-8").splitlines()
    assert rows[-2:] == ["000002,2026-01-02,False", "000003,2026-01-02,True"]
    assert _append_current_status(status, partition, date(2026, 1, 2)) == 0


def test_shadow_recognizes_scheduler_success_log_encoding(tmp_path):
    log = tmp_path / "quant-minute-20260102-retry.log"
    log.write_text("20260102: wrote 3 stocks; 3 with minute bars\n", encoding="utf-16-le")

    assert _has_success_log(log)


def test_shadow_skips_dates_without_a_benchmark_session(tmp_path):
    calendar = tmp_path / "calendar.jsonl.gz"
    with gzip.open(calendar, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps({"data": {"datetime": "2026-01-02 00:00:00"}}) + "\n")

    result = run_shadow(
        input_root=tmp_path / "missing-history",
        current_partition_root=tmp_path / "missing-current",
        references_root=tmp_path / "missing-references",
        source_status_path=tmp_path / "missing-status.csv",
        calendar_path=calendar,
        output_root=tmp_path / "output",
        today=date(2026, 1, 3),
    )

    assert result is None
