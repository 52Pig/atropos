"""Generate and package the R-21 same-month limit-up recall route.

The route derives daily limit-up events from PIT minute partitions. Candidate
generation never reads the future-label dataset. The optional evaluation step
is delegated to the shared incremental and multi-route evaluators.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

try:
    import orjson
except ImportError:  # pragma: no cover
    orjson = None

from .storage import write_csv, write_json

ROUTE_NAMES = (
    "r21_same_month_limit_up",
    "r21_same_month_presence",
    "r21_other_months",
    "r21_other_months_excluding_same_month",
)
HOLDING_FIELDS = [
    "date",
    "symbol",
    "factor",
    "factor_status",
    "factor_version",
    "score",
    "rank",
    "side",
]


def _iter_partition(path: Path):
    with path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = orjson.loads(line) if orjson else json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"PIT partition line is not an object: {path}")
            yield from row.items()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _trade_date(path: Path) -> date:
    token = path.stem[-8:]
    return date(int(token[:4]), int(token[4:6]), int(token[6:]))


def _board_ratio(symbol: str) -> tuple[str, Decimal]:
    code = symbol[:6]
    if code.startswith(("688", "689")):
        return "star", Decimal("0.20")
    if code.startswith(("300", "301", "302")):
        return "chinext", Decimal("0.20")
    if code.startswith(("4", "8", "92")):
        return "beijing", Decimal("0.30")
    return "main", Decimal("0.10")


def _limit_price(pre_close: float, ratio: Decimal) -> float:
    value = (Decimal(str(pre_close)) * (Decimal("1") + ratio)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    return float(value)


def _minute_ohlc(info: dict, rows: list[list]) -> tuple[float | None, float | None, int]:
    post_close = info.get("post_close") or {}
    close = post_close.get("bar_close")
    high = post_close.get("bar_high")
    if close is not None and high is not None:
        return close, high, len(rows)
    values = []
    highs = []
    for row in rows:
        if len(row) < 4:
            continue
        try:
            values.append(float(row[2]))
            highs.append(float(row[3]))
        except (TypeError, ValueError):
            continue
    return (values[-1] if values else None), (max(highs) if highs else None), len(values)


def _partition_paths(input_root: Path, start_year: int, end_year: int) -> list[Path]:
    paths = []
    for year in range(start_year, end_year + 1):
        root = input_root / str(year)
        paths.extend(root.glob("hs_quant_base_*.json"))
    return sorted(paths, key=_trade_date)


def _event_row(
    symbol: str, info: dict, rows: list[list], first_trade: date, day: date
) -> dict | None:
    if day == first_trade:
        return None
    post_close = info.get("post_close") or {}
    pre_close = post_close.get("pre_close")
    try:
        pre_close = float(pre_close)
    except (TypeError, ValueError):
        return None
    if pre_close <= 0:
        return None
    close, high, minute_count = _minute_ohlc(info, rows)
    if close is None or high is None or minute_count < 100:
        return None
    board, ratio = _board_ratio(symbol)
    limit_up = _limit_price(pre_close, ratio)
    if close < limit_up:
        return None
    return {
        "symbol": symbol,
        "date": day,
        "board": board,
        "limit_up_price": limit_up,
        "pre_close": pre_close,
        "close": close,
        "high": high,
        "source_type": "minute_derived_board_rule",
        "rule_version": "board_ratio_v1",
        "minute_count": minute_count,
    }


def _event_stats(events: dict[tuple[int, int], dict[str, list[dict]]], year: int, month: int):
    same = events.get((year - 1, month), {})
    other: dict[str, list[dict]] = defaultdict(list)
    for (event_year, event_month), rows in events.items():
        if event_year == year - 1 and event_month != month:
            for symbol, values in rows.items():
                other[symbol].extend(values)
    return same, other


def _rank_candidates(stats: dict[str, list[dict]], mode: str, limit: int = 100):
    ranking = []
    for symbol, values in stats.items():
        if not values:
            continue
        dates = sorted(value["date"] for value in values)
        count = len(values)
        last = dates[-1]
        if mode == "presence":
            key = (-last.toordinal(), symbol)
        else:
            key = (-count, -last.toordinal(), symbol)
        ranking.append((key, symbol, count, last))
    ranking.sort(key=lambda item: item[0])
    return [(symbol, float(count), last) for _, symbol, count, last in ranking[:limit]]


def _write_route(path: Path, day: date, rows: list[tuple[str, float, date]], route: str) -> None:
    output = []
    for rank, (symbol, score, _) in enumerate(rows, start=1):
        output.append(
            {
                "date": day.isoformat(),
                "symbol": symbol,
                "factor": route,
                "factor_status": "exploratory",
                "factor_version": "0.2.0",
                "score": f"{score:.12g}",
                "rank": rank,
                "side": "long",
            }
        )
    write_csv(path, HOLDING_FIELDS, output)


def generate(input_root: Path, output_root: Path, start: date, end: date) -> Path:
    """Generate R-21 holdings and a label-free audit manifest."""
    paths = _partition_paths(input_root, start.year - 1, end.year)
    if not paths:
        raise FileNotFoundError(f"No PIT minute partitions under {input_root}")
    event_map: dict[tuple[int, int], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    first_trade: dict[str, date] = {}
    audit = defaultdict(int)
    for path in paths:
        day = _trade_date(path)
        if day > end:
            break
        for symbol, record in _iter_partition(path):
            info = record.get("i") or {}
            rows = record.get("d") or []
            symbol = str(symbol)[:6].zfill(6)
            first_trade.setdefault(symbol, day)
            event = _event_row(symbol, info, rows, first_trade[symbol], day)
            if event is not None:
                event_map[(day.year, day.month)][symbol].append(event)
                audit["closed_limit_up_events"] += 1
            audit["security_days"] += 1
            audit["minute_days"] += int(bool(rows))
    holdings_root = output_root / "recall"
    for route in ROUTE_NAMES:
        (holdings_root / "holdings" / route).mkdir(parents=True, exist_ok=True)
    generated_days = 0
    for path in paths:
        day = _trade_date(path)
        if day < start:
            continue
        if day > end:
            break
        same, other = _event_stats(event_map, day.year, day.month)
        current_symbols = set()
        for raw_symbol, record in _iter_partition(path):
            symbol = str(raw_symbol)[:6].zfill(6)
            if symbol == "000300" or day == first_trade.get(symbol):
                continue
            info = record.get("i") or {}
            post_close = info.get("post_close") or {}
            if float(post_close.get("daily_volume") or 0) <= 0:
                continue
            current_symbols.add(symbol)
        same = {symbol: values for symbol, values in same.items() if symbol in current_symbols}
        other = {symbol: values for symbol, values in other.items() if symbol in current_symbols}
        same_rows = _rank_candidates(same, "frequency")
        presence_rows = _rank_candidates(same, "presence")
        other_rows = _rank_candidates(other, "frequency")
        excluded_other = {symbol: values for symbol, values in other.items() if symbol not in same}
        excluded_rows = _rank_candidates(excluded_other, "frequency")
        for route, rows in zip(ROUTE_NAMES, (same_rows, presence_rows, other_rows, excluded_rows)):
            _write_route(holdings_root / "holdings" / route / f"{day:%Y%m%d}.csv", day, rows, route)
        generated_days += 1
        audit["signal_days"] += 1
        audit["same_month_candidates"] += len(same_rows)
    for route in ROUTE_NAMES:
        (holdings_root / "holdings" / route).mkdir(parents=True, exist_ok=True)
    outputs = {}
    for file in holdings_root.glob("holdings/*/*.csv"):
        outputs[str(file.relative_to(holdings_root)).replace("\\", "/")] = _sha256(file)
    routes = []
    for route in ROUTE_NAMES:
        routes.append({"name": route, "status": "exploratory", "version": "0.2.0"})
    catalog = []
    for route in routes:
        catalog.append(route)
    write_json(holdings_root / "factor_catalog.json", catalog)
    outputs["factor_catalog.json"] = _sha256(holdings_root / "factor_catalog.json")
    manifest = {
        "schema_version": 2,
        "stage": "stage1",
        "status": "complete",
        "run_id": output_root.name,
        "route": "r21_same_month_limit_up",
        "route_version": "0.2.0",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "baseline_routes_available": [
            "momentum_60_skip_1",
            "intraday_price_elasticity_ols",
            "r10_trend_band",
        ],
        "board_ratio_version": "board_ratio_v1",
        "board_ratios": {"main": 0.10, "star": 0.20, "chinext": 0.20, "beijing": 0.30},
        "price_basis": "unadjusted_minute_ohlc_and_previous_close",
        "st_rule": "excluded_from_trigger_without_st_status_dependency",
        "first_listing_day": "excluded",
        "resumption_day": "normal_board_ratio",
        "input_root": str(input_root.resolve()),
        "input_files": [{"path": str(path.resolve()), "sha256": _sha256(path)} for path in paths],
        "audit": dict(audit),
        "outputs": outputs,
    }
    write_json(holdings_root / "manifest.json", manifest)
    return output_root


def generate_from_daily(daily_root: Path, output_root: Path, start: date, end: date) -> Path:
    """Generate from the project's minute-derived daily market conversion."""
    files = sorted(daily_root.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No converted daily market files under {daily_root}")
    events: dict[tuple[int, int], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    availability: dict[str, set[date]] = defaultdict(set)
    first_trade: dict[str, date] = {}
    audit = defaultdict(int)
    source_files = []
    for path in files:
        symbol = path.stem[:6].zfill(6)
        source_files.append({"path": str(path.resolve()), "sha256": _sha256(path)})
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
        if not rows:
            continue
        first_trade[symbol] = date.fromisoformat(rows[0]["date"])
        for row in rows:
            try:
                day = date.fromisoformat(row["date"])
                close = float(row["close"])
                high = float(row["high"])
                pre_close = float(row["prev_close"])
                volume = float(row.get("volume") or 0)
            except (TypeError, ValueError):
                continue
            if start <= day <= end and volume > 0:
                availability[symbol].add(day)
            if day < start - (end - start):
                continue
            if day < date(start.year - 1, 1, 1) or day > end:
                continue
            if day == first_trade[symbol] or pre_close <= 0 or close <= 0 or high <= 0:
                continue
            board, ratio = _board_ratio(symbol)
            limit_up = _limit_price(pre_close, ratio)
            audit["daily_rows"] += 1
            if close >= limit_up:
                events[(day.year, day.month)][symbol].append(
                    {
                        "symbol": symbol,
                        "date": day,
                        "board": board,
                        "limit_up_price": limit_up,
                        "pre_close": pre_close,
                        "close": close,
                        "high": high,
                        "source_type": "minute_derived_board_rule",
                        "rule_version": "board_ratio_v1",
                    }
                )
                audit["closed_limit_up_events"] += 1
    holdings_root = output_root / "recall"
    for route in ROUTE_NAMES:
        (holdings_root / "holdings" / route).mkdir(parents=True, exist_ok=True)
    signal_days = sorted(
        {day for values in availability.values() for day in values if start <= day <= end}
    )
    for day in signal_days:
        same, other = _event_stats(events, day.year, day.month)
        same = {
            symbol: values
            for symbol, values in same.items()
            if day in availability.get(symbol, set())
        }
        other = {
            symbol: values
            for symbol, values in other.items()
            if day in availability.get(symbol, set())
        }
        rows_by_route = (
            _rank_candidates(same, "frequency"),
            _rank_candidates(same, "presence"),
            _rank_candidates(other, "frequency"),
            _rank_candidates({s: v for s, v in other.items() if s not in same}, "frequency"),
        )
        for route, rows in zip(ROUTE_NAMES, rows_by_route):
            _write_route(holdings_root / "holdings" / route / f"{day:%Y%m%d}.csv", day, rows, route)
    outputs = {}
    for file in holdings_root.glob("holdings/*/*.csv"):
        outputs[str(file.relative_to(holdings_root)).replace("\\", "/")] = _sha256(file)
    catalog = [
        {"name": route, "status": "exploratory", "version": "0.2.0"} for route in ROUTE_NAMES
    ]
    write_json(holdings_root / "factor_catalog.json", catalog)
    outputs["factor_catalog.json"] = _sha256(holdings_root / "factor_catalog.json")
    conversion = daily_root.parent / "pit_conversion_manifest.json"
    manifest = {
        "schema_version": 2,
        "stage": "stage1",
        "status": "complete",
        "run_id": output_root.name,
        "route": "r21_same_month_limit_up",
        "route_version": "0.2.0",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "baseline_routes_available": [
            "momentum_60_skip_1",
            "intraday_price_elasticity_ols",
            "r10_trend_band",
        ],
        "board_ratio_version": "board_ratio_v1",
        "board_ratios": {"main": 0.10, "star": 0.20, "chinext": 0.20, "beijing": 0.30},
        "price_basis": "minute_derived_unadjusted_daily_ohlc",
        "st_rule": "excluded_from_trigger_without_st_status_dependency",
        "first_listing_day": "excluded",
        "resumption_day": "normal_board_ratio",
        "input_files": source_files
        + (
            [{"path": str(conversion.resolve()), "sha256": _sha256(conversion)}]
            if conversion.is_file()
            else []
        ),
        "audit": {**dict(audit), "signal_days": len(signal_days), "daily_files": len(files)},
        "outputs": outputs,
    }
    write_json(holdings_root / "manifest.json", manifest)
    return output_root


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--daily-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2021, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025, 12, 31))
    args = parser.parse_args(argv)
    if args.daily_root:
        generate_from_daily(args.daily_root, args.output, args.start, args.end)
    else:
        generate(args.input, args.output, args.start, args.end)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
