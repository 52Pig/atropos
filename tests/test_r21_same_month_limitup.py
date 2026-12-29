import csv
import gzip
import json
from datetime import date, timedelta
from pathlib import Path

from backtest.recall_pipeline.r21_same_month_limitup_research import main


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_r21_freezes_pit_eligible_candidates_and_generates_shared_report(tmp_path):
    market_dir = tmp_path / "market"
    market_dir.mkdir()
    sessions = []
    current = date(2020, 12, 1)
    while len(sessions) < 25:
        if current.weekday() < 5:
            sessions.append(current)
        current += timedelta(days=1)
    signal_day = sessions[-1]
    _write_csv(
        market_dir / "000001.csv",
        ["date", "close", "volume"],
        [{"date": day.isoformat(), "close": "10", "volume": "100"} for day in sessions],
    )
    _write_csv(
        market_dir / "000002.csv",
        ["date", "close", "volume"],
        [{"date": signal_day.isoformat(), "close": "10", "volume": "100"}],
    )
    _write_csv(
        market_dir / "000003.csv",
        ["date", "close", "volume"],
        [{"date": signal_day.isoformat(), "close": "10", "volume": "100"}],
    )

    status_file = tmp_path / "point_in_time_status.csv"
    _write_csv(
        status_file,
        ["symbol", "date", "is_st"],
        [
            {"symbol": "000002", "date": "2020-12-01", "is_st": "false"},
            {"symbol": "000003", "date": "2020-12-01", "is_st": "true"},
        ],
    )
    reference_root = tmp_path / "references"
    stock_root = reference_root / "stock_basic"
    stock_root.mkdir(parents=True)
    stock_basic = {
        "response": {
            "data": {
                "fields": ["symbol", "list_date"],
                "items": [["000002", "20201201"], ["000003", "20201201"]],
            }
        }
    }
    with gzip.open(stock_root / "fixture.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(stock_basic, stream)

    event_file = tmp_path / "events.json"
    event_file.write_text(
        json.dumps(
            {
                "closed_limit_up_events": [
                    {"symbol": "000002", "date": "2020-01-07"},
                    {"symbol": "000003", "date": "2020-01-08"},
                ]
            }
        ),
        encoding="utf-8",
    )

    source_routes = {
        "momentum_60_skip_1": "000004",
        "intraday_price_elasticity_ols": "000005",
        "r10_trend_band": "000006",
    }
    source_dirs = {}
    for route, symbol in source_routes.items():
        route_dir = tmp_path / "baseline" / "recall" / "holdings" / route
        source_dirs[route] = route_dir
        route_dir.parent.parent.mkdir(parents=True, exist_ok=True)
        (route_dir.parent.parent / "manifest.json").write_text(
            json.dumps({"status": "complete", "run_id": route}), encoding="utf-8"
        )
        _write_csv(
            route_dir / f"{signal_day:%Y%m%d}.csv",
            [
                "date",
                "symbol",
                "factor",
                "factor_status",
                "factor_version",
                "score",
                "rank",
                "side",
            ],
            [
                {
                    "date": signal_day.isoformat(),
                    "symbol": symbol,
                    "factor": route,
                    "factor_status": "exploratory",
                    "factor_version": "test",
                    "score": "1",
                    "rank": 1,
                    "side": "long",
                }
            ],
        )

    dataset_root = tmp_path / "dataset"
    labels_root = dataset_root / "labels"
    labels_root.mkdir(parents=True)
    (dataset_root / "manifest.json").write_text(
        json.dumps({"dataset_version": "v2", "symbol_aliases": {}}), encoding="utf-8"
    )
    _write_csv(
        labels_root / "202101.csv",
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
                "signal_date": signal_day.isoformat(),
                "symbol": symbol,
                "security_id": "",
                "label_status": "valid",
                "recall_target": "true" if symbol in ("000002", "000004") else "false",
                "forward_return_5d": "0.05" if symbol in ("000002", "000004") else "-0.01",
            }
            for symbol in ("000002", "000004", "000005", "000006")
        ],
    )

    run_root = tmp_path / "run"
    main(
        [
            "--market-dir",
            str(market_dir),
            "--status-file",
            str(status_file),
            "--reference-root",
            str(reference_root),
            "--events",
            str(event_file),
            "--r18-holdings",
            str(source_dirs["intraday_price_elasticity_ols"]),
            "--r10-holdings",
            str(source_dirs["r10_trend_band"]),
            "--momentum-holdings",
            str(source_dirs["momentum_60_skip_1"]),
            "--dataset-root",
            str(dataset_root),
            "--run-root",
            str(run_root),
            "--timeout-seconds",
            "30",
        ]
    )

    route_file = (
        run_root / "recall" / "holdings" / "r21_same_month_limit_up" / f"{signal_day:%Y%m%d}.csv"
    )
    with route_file.open(encoding="utf-8", newline="") as stream:
        candidates = list(csv.DictReader(stream))
    assert [row["symbol"] for row in candidates] == ["000002"]

    manifest = json.loads((run_root / "recall" / "manifest.json").read_text(encoding="utf-8"))
    day_coverage = manifest["candidate_coverage"][signal_day.isoformat()]
    assert day_coverage["historical_event_symbols"] == 2
    assert day_coverage["eligible_current_event_symbols"] == 1
    assert day_coverage["excluded_reasons"] == {"st_security": 1}
    assert (run_root / "evaluations" / "multi_route_b500.json").is_file()
