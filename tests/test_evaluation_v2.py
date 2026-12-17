import csv
import gzip
import json
from datetime import date

import numpy as np
import pytest

from backtest.recall_pipeline.evaluation_v2 import build_v2, _day, _execution_states
from backtest.recall_pipeline.label_evaluation import _evaluate_day
from execution.market_rules import daily_limit_cents


def test_high_hurdle_and_blocked_orders():
    dates = [f"2025-01-{i:02}" for i in range(6, 13)]
    symbols = np.array([f"{i:06}" for i in range(1, 10)])
    codes = np.tile(symbols.astype(int), (7, 1))
    raw = np.tile([10.0, 10, 10, 10, 100, 1000, 1, 10], (7, 9, 1))
    raw[5, :, :4] = 10.5
    raw[1, 0, 1] = 10.5
    raw[5, 1, :4] = 10.30
    raw[1, 2, :4] = 11
    raw[5, 3, :4] = 9
    raw[1, 4, 4] = 0
    codes[1, 5] = 0
    raw[1, 5] = np.nan
    raw[5, 6, :4] = 5.25
    raw[5, 6, 6:] = [2, 5]
    raw[1, 7, 1] = 11
    raw[5, 7, :4] = 11.5
    raw[5, 7, 7] = 11
    raw[5, 8, :4] = 10.51
    market = dates, symbols, codes, raw, np.zeros_like(codes), np.full_like(codes, 30), {}
    states = _execution_states(*market, lambda: None)
    f, summary = _day(0, market, states, 20, 1)
    assert f.loc[0, "open_return_5d"] > 0.03 and f.loc[0, "forward_return_5d"] == 0
    assert f.loc[1, "forward_return_5d"] == 0.03
    assert f.reason.tolist() == ["below_or_equal_threshold"] * 2 + [
        "open_limit_up",
        "close_limit_down",
        "suspended",
        "unknown_entry",
        "hit",
        "hit",
        "hit",
    ]
    assert f.loc[3, "delayed_exit_days"] == 1
    assert f.loc[6, "forward_return_5d"] == pytest.approx(0.05)
    assert f.loc[6, "net_return_5d"] < 0.05
    assert f.loc[8, "rank_target"] == "true"
    assert summary["valid_labels"] == 8 and summary["blocked_labels"] == 3
    assert summary["recall_target_count"] == 3
    assert _day(2, market, states, 20, 1)[1]["not_matured_symbols"] == 9
    labels = f.fillna("").to_dict("records")
    metrics = _evaluate_day("recall", "trial", dates[0], labels, [{"symbol": s} for s in symbols])
    assert metrics["precision_recall_target"] == 3 / 8
    assert metrics["recall_recall_target"] == 1


def test_band_rounding():
    upper, lower = daily_limit_cents(
        np.array([1005, 1005, 1005, 1005]),
        np.array([10, 20, 30, 10]),
        np.array([False, True, False, True]),
    )
    assert upper.tolist() == [1106, 1206, 1307, 1055]
    assert lower.tolist() == [905, 804, 704, 955]


def test_day_without_eligible_symbols_returns_empty_frame():
    dates = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09"]
    symbols = np.array(["000001"])
    codes = np.zeros((len(dates), 1), dtype=int)
    raw = np.full((len(dates), 1, 8), np.nan)
    market = dates, symbols, codes, raw, np.zeros_like(codes), np.full_like(codes, 30), {}
    states = _execution_states(*market, lambda: None)

    frame, summary = _day(0, market, states, 20, 1)

    assert frame.empty
    assert list(frame.columns[:2]) == ["symbol", "security_id"]
    assert summary["evaluation_universe_size"] == 0


def test_v2_cross_code_calendar_and_status(tmp_path):
    root = tmp_path / "prepared"
    daily = root / "daily_market"
    daily.mkdir(parents=True)
    refs = tmp_path / "references"

    def cache(name, fields, items):
        (refs / name).mkdir(parents=True)
        with gzip.open(refs / name / "data.json.gz", "wt") as out:
            json.dump(
                {
                    "request": {"api_name": name},
                    "response": {"code": 0, "data": {"fields": fields, "items": items}},
                },
                out,
            )

    ds = [f"2025-01-{i:02}" for i in [2, 3, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17]]
    compact = [s.replace("-", "") for s in ds]
    cache("trade_cal", ["cal_date", "exchange", "is_open"], [[d, "SSE", 1] for d in compact])
    cache(
        "bse_mapping", ["o_code", "n_code", "list_date"], [["830001.BJ", "920001.BJ", compact[0]]]
    )
    cache(
        "stk_limit",
        ["ts_code", "trade_date", "up_limit", "down_limit"],
        [["920001.BJ", compact[7], 10, 8]],
    )
    (daily / "000300.csv").write_text("date\n" + "\n".join(ds))
    (root / "pit_conversion_manifest.json").write_text(
        json.dumps(
            {
                "period": [ds[0], ds[-1]],
                "conversion": {
                    "adj_factor": "adjustment_weight",
                    "adjustment_weight": "future_actions=false",
                },
                "partitions": [{"path": d + ".json"} for d in compact],
                "stock_days": len(ds),
            }
        )
    )
    (root / "point_in_time_status.csv").write_text(
        f"symbol,date,is_st\n830001,{ds[0]},false\n920001,{ds[-1]},true\n"
    )
    for sym, days in [("830001", ds[:7]), ("920001", ds[7:])]:
        (daily / (sym + ".csv")).write_text(
            "date,open,high,low,close,volume,amount,adj_factor,prev_close\n"
            + "".join(f"{d},10,10,10,10,100,1000,1,10\n" for d in days)
        )
    dest = tmp_path / "v2"

    def run():
        return build_v2(
            root,
            refs,
            dest,
            date.fromisoformat(ds[0]),
            date.fromisoformat(ds[-1]),
            minimum_listing_sessions=5,
        )

    run()
    with (dest / "labels/202501.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["signal_date"] == ds[5]
    assert rows[0]["symbol"] == "830001" and rows[0]["security_id"] == "920001"
    assert rows[0]["label_status"] == "valid"
    assert rows[1]["reason"] == "open_limit_up"
    assert rows[-1]["signal_date"] == ds[-2]
    with pytest.raises(FileExistsError):
        run()
    dest = tmp_path / "bad"
    (daily / "000300.csv").write_text("date\n" + "\n".join(ds[1:]))
    with pytest.raises(ValueError, match="calendar"):
        run()
    assert not dest.exists()
