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
import math
import shutil
from collections import defaultdict
import bisect
import gzip
from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

try:
    import orjson
except ImportError:  # pragma: no cover
    orjson = None

from .storage import write_csv, write_json
from execution.market_rules import price_limit_ratio

ROUTE_NAMES = (
    "r21_same_month_limit_up",
    "r21_same_month_presence",
    "r21_other_months",
    "r21_other_months_excluding_same_month",
)
ROUTE_VERSION = "0.4.0"
RULE_VERSION = "board_ratio_v2"
LISTING_INITIAL_SESSIONS = 5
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


def _capture_shadow_snapshot(
    signal_day: date,
    minute_partition: Path,
    references_root: Path,
    status_path: Path,
    trading_calendar_path: Path,
    snapshot_root: Path,
    input_available_at: str,
    availability_evidence: str,
) -> dict:
    """Persist the exact day input and metadata before a shadow candidate run."""
    received_at = datetime.fromisoformat(input_available_at.replace("Z", "+00:00"))
    if received_at.tzinfo is None or received_at.utcoffset() is None:
        raise ValueError("input_available_at must include an explicit timezone")
    captured_at = datetime.now(timezone.utc)
    received_at = received_at.astimezone(timezone.utc)
    if received_at > captured_at:
        raise ValueError("input_available_at cannot be later than snapshot capture")
    if _trade_date(minute_partition) != signal_day:
        raise ValueError("The shadow minute partition must match the signal date")

    snapshot_root = snapshot_root.resolve()
    final_dir = snapshot_root / signal_day.isoformat()
    if final_dir.exists():
        raise FileExistsError(f"Shadow snapshot already exists and cannot be replaced: {final_dir}")
    building_dir = snapshot_root / f".{signal_day.isoformat()}.building"
    if building_dir.exists():
        raise FileExistsError(f"Shadow snapshot staging path already exists: {building_dir}")
    (building_dir / "minute").mkdir(parents=True)
    (building_dir / "status").mkdir()
    (building_dir / "calendar").mkdir()
    (building_dir / "references" / "stock_basic").mkdir(parents=True)

    sources = [
        (minute_partition, building_dir / "minute" / minute_partition.name),
        (status_path, building_dir / "status" / status_path.name),
        (trading_calendar_path, building_dir / "calendar" / trading_calendar_path.name),
    ]
    sources.extend(
        (path, building_dir / "references" / "stock_basic" / path.name)
        for path in sorted((references_root / "stock_basic").glob("*.json.gz"))
    )
    if not status_path.is_file() or not trading_calendar_path.is_file() or not sources[3:]:
        raise FileNotFoundError(
            "Shadow snapshot requires PIT status, calendar and listing references"
        )

    files = []
    for source, destination in sources:
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, destination)
        source_hash = _sha256(source)
        snapshot_hash = _sha256(destination)
        if source_hash != snapshot_hash:
            raise ValueError(f"Snapshot hash mismatch after copy: {source}")
        files.append(
            {
                "source_path": str(source.resolve()),
                "snapshot_path": str(destination.relative_to(building_dir)).replace("\\", "/"),
                "sha256": snapshot_hash,
                "size_bytes": destination.stat().st_size,
            }
        )
    manifest = {
        "schema_version": 1,
        "kind": "r21_forward_shadow_input_snapshot",
        "signal_date": signal_day.isoformat(),
        "input_available_at_utc": received_at.isoformat(),
        "availability_evidence": availability_evidence,
        "snapshot_captured_at_utc": captured_at.isoformat(),
        "immutable_after_creation": True,
        "files": files,
    }
    write_json(building_dir / "snapshot_manifest.json", manifest)
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    building_dir.replace(final_dir)
    manifest["snapshot_dir"] = str(final_dir)
    manifest["snapshot_manifest_sha256"] = _sha256(final_dir / "snapshot_manifest.json")
    return manifest


def _trade_date(path: Path) -> date:
    token = path.stem[-8:]
    return date(int(token[:4]), int(token[4:6]), int(token[6:]))


def _board_ratio(symbol: str, trade_day: date) -> tuple[str, Decimal]:
    code = symbol[:6]
    if code.startswith(("688", "689")):
        board = "star"
    elif code.startswith(("300", "301", "302")):
        board = "chinext"
    elif code.startswith(("4", "8", "92")):
        board = "beijing"
    else:
        board = "main"
    return board, Decimal(str(price_limit_ratio(code, trade_day)))


def _load_listing_dates(references_root: Path) -> tuple[dict[str, date], list[dict]]:
    listing_dates: dict[str, date] = {}
    fingerprints = []
    for path in sorted((references_root / "stock_basic").glob("*.json.gz")):
        fingerprints.append({"path": str(path.resolve()), "sha256": _sha256(path)})
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            payload = json.load(stream)
        response = payload.get("response", {})
        data = response.get("data", {})
        fields = data.get("fields", [])
        if not fields:
            continue
        indices = {name: index for index, name in enumerate(fields)}
        symbol_index = indices.get("symbol")
        listing_index = indices.get("list_date")
        if symbol_index is None or listing_index is None:
            continue
        for values in data.get("items", []):
            symbol = str(values[symbol_index])[:6].zfill(6)
            raw_date = values[listing_index]
            if not symbol.isdigit() or not raw_date or len(str(raw_date)) != 8:
                continue
            listed = date(int(raw_date[:4]), int(raw_date[4:6]), int(raw_date[6:8]))
            previous = listing_dates.setdefault(symbol, listed)
            if previous != listed:
                raise ValueError(f"Conflicting listing dates for {symbol}")
    if not listing_dates:
        raise FileNotFoundError(f"No usable Tushare stock_basic records under {references_root}")
    return listing_dates, fingerprints


def _load_st_timeline(status_path: Path) -> tuple[dict[str, list[tuple[date, bool]]], str]:
    timeline: dict[str, list[tuple[date, bool]]] = defaultdict(list)
    if not status_path.is_file():
        raise FileNotFoundError(f"Missing PIT ST status transitions: {status_path}")
    with status_path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            symbol = str(row.get("symbol") or "")[:6].zfill(6)
            raw_date = row.get("date")
            if not symbol.isdigit() or not raw_date:
                continue
            timeline[symbol].append((date.fromisoformat(raw_date), row["is_st"].lower() == "true"))
    for values in timeline.values():
        values.sort(key=lambda item: item[0])
    return timeline, _sha256(status_path)


def _st_status_on(
    timeline: dict[str, list[tuple[date, bool]]], symbol: str, day: date
) -> bool | None:
    changes = timeline.get(symbol)
    if not changes:
        return None
    position = bisect.bisect_right(changes, (day, True)) - 1
    return changes[position][1] if position >= 0 else None


def _listing_age(
    calendar: list[date], listing_dates: dict[str, date], symbol: str, day: date
) -> int | None:
    listed = listing_dates.get(symbol)
    if listed is None:
        return None
    first_session = bisect.bisect_left(calendar, listed)
    position = bisect.bisect_left(calendar, day)
    if first_session >= len(calendar) or position >= len(calendar) or calendar[position] != day:
        return None
    return position - first_session


def _limit_price(pre_close: float, ratio: Decimal) -> float:
    value = (Decimal(str(pre_close)) * (Decimal("1") + ratio)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    return float(value)


def _minute_ohlc(info: dict, rows: list[list]) -> tuple[float | None, float | None, int]:
    post_close = info.get("post_close") or {}
    weight = info.get("adjustment_weight")
    try:
        weight = float(weight)
    except (TypeError, ValueError):
        return None, None, 0
    if not math.isfinite(weight) or weight <= 0:
        return None, None, 0
    values = []
    highs = []
    last_timestamp = None
    for row in rows:
        if len(row) < 4:
            continue
        try:
            timestamp = str(row[0])
            close = float(row[2]) / weight
            high = float(row[3]) / weight
        except (TypeError, ValueError):
            continue
        values.append(close)
        highs.append(high)
        last_timestamp = timestamp
    day = str(info.get("trade_date") or "")
    if not values or last_timestamp != f"{day}150000":
        return None, None, 0
    expected_close = post_close.get("bar_close")
    expected_high = post_close.get("bar_high")
    if expected_close is not None and abs(values[-1] * weight - float(expected_close)) > 0.02:
        return None, None, 0
    if expected_high is not None and abs(max(highs) * weight - float(expected_high)) > 0.02:
        return None, None, 0
    return values[-1], max(highs), len(values)


def _partition_paths(input_root: Path, start_year: int, end_year: int) -> list[Path]:
    paths = []
    for year in range(start_year, end_year + 1):
        root = input_root / str(year)
        paths.extend(root.glob("hs_quant_base_*.json"))
    return sorted(paths, key=_trade_date)


def _load_trading_calendar(path: Path) -> list[date]:
    days = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            payload = json.loads(line)
            raw = payload["data"]["datetime"][:10]
            days.append(date.fromisoformat(raw))
    if not days or days != sorted(set(days)):
        raise ValueError(f"Trading calendar must contain unique sorted sessions: {path}")
    return days


def _event_row(
    symbol: str,
    info: dict,
    rows: list[list],
    day: date,
    listing_age: int | None,
    st_timeline: dict[str, list[tuple[date, bool]]],
) -> dict | None:
    if (
        listing_age is None
        or listing_age < LISTING_INITIAL_SESSIONS
        or _st_status_on(st_timeline, symbol, day) is not False
    ):
        return None
    post_close = info.get("post_close") or {}
    pre_close = post_close.get("pre_close")
    try:
        pre_close = float(pre_close)
        adjustment_weight = float(info.get("adjustment_weight"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(adjustment_weight) or adjustment_weight <= 0 or pre_close <= 0:
        return None
    pre_close /= adjustment_weight
    close, high, minute_count = _minute_ohlc(info, rows)
    if close is None or high is None or minute_count < 100:
        return None
    board, ratio = _board_ratio(symbol, day)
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
        "rule_version": RULE_VERSION,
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
                "factor_version": ROUTE_VERSION,
                "score": f"{score:.12g}",
                "rank": rank,
                "side": "long",
            }
        )
    write_csv(path, HOLDING_FIELDS, output)


def generate(
    input_root: Path,
    output_root: Path,
    start: date,
    end: date,
    references_root: Path,
    status_path: Path,
    trading_calendar_path: Path,
    *,
    shadow_snapshot_root: Path | None = None,
    input_available_at: str | None = None,
    availability_evidence: str | None = None,
    current_partition_path: Path | None = None,
) -> Path:
    """Generate R-21 holdings and a label-free audit manifest."""
    paths = _partition_paths(input_root, start.year - 1, end.year)
    if current_partition_path is not None:
        paths = sorted([*paths, current_partition_path], key=_trade_date)
    if not paths:
        raise FileNotFoundError(f"No PIT minute partitions under {input_root}")
    shadow_snapshot = None
    if (shadow_snapshot_root is None) != (input_available_at is None):
        raise ValueError(
            "Shadow snapshots require both a snapshot root and input availability time"
        )
    if shadow_snapshot_root is not None:
        if start != end:
            raise ValueError("Forward shadow snapshot mode accepts exactly one signal date")
        if availability_evidence not in {
            "upstream_receive_log",
            "local_file_mtime",
            "local_file_mtime_with_success_log",
        }:
            raise ValueError("Shadow snapshots require an explicit availability evidence source")
        current_partition = next((path for path in paths if _trade_date(path) == end), None)
        if current_partition is None:
            raise FileNotFoundError(f"No PIT minute partition for signal date {end}")
        shadow_snapshot = _capture_shadow_snapshot(
            end,
            current_partition,
            references_root,
            status_path,
            trading_calendar_path,
            shadow_snapshot_root,
            input_available_at,
            availability_evidence,
        )
        snapshot_partition = Path(shadow_snapshot["snapshot_dir"]) / next(
            item["snapshot_path"]
            for item in shadow_snapshot["files"]
            if item["source_path"] == str(current_partition.resolve())
        )
        paths = [snapshot_partition if path == current_partition else path for path in paths]
        snapshot_root = Path(shadow_snapshot["snapshot_dir"])
        status_path = snapshot_root / "status" / status_path.name
        trading_calendar_path = snapshot_root / "calendar" / trading_calendar_path.name
        references_root = snapshot_root / "references"
    event_map: dict[tuple[int, int], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    listing_dates, listing_fingerprints = _load_listing_dates(references_root)
    st_timeline, st_fingerprint = _load_st_timeline(status_path)
    calendar = _load_trading_calendar(trading_calendar_path)
    audit = defaultdict(int)
    for path in paths:
        day = _trade_date(path)
        if day > end:
            break
        for symbol, record in _iter_partition(path):
            info = record.get("i") or {}
            rows = record.get("d") or []
            symbol = str(symbol)[:6].zfill(6)
            age = _listing_age(calendar, listing_dates, symbol, day)
            audit["missing_listing_date_stock_days"] += int(age is None)
            audit["listing_initial_excluded_stock_days"] += int(
                age is not None and age < LISTING_INITIAL_SESSIONS
            )
            st_status = _st_status_on(st_timeline, symbol, day)
            audit["missing_st_status_stock_days"] += int(st_status is None)
            audit["st_excluded_stock_days"] += int(st_status is True)
            event = _event_row(symbol, info, rows, day, age, st_timeline)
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
            age = _listing_age(calendar, listing_dates, symbol, day)
            if (
                symbol == "000300"
                or age is None
                or age < LISTING_INITIAL_SESSIONS
                or _st_status_on(st_timeline, symbol, day) is not False
            ):
                continue
            info = record.get("i") or {}
            post_close = info.get("post_close") or {}
            daily_volume = post_close.get("daily_volume")
            if daily_volume is None and day == end:
                daily_volume = sum(
                    float(row[5])
                    for row in record.get("d") or []
                    if len(row) > 5 and row[5] is not None
                )
            if float(daily_volume or 0) <= 0:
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
        routes.append({"name": route, "status": "exploratory", "version": ROUTE_VERSION})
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
        "route_version": ROUTE_VERSION,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_routes_available": [
            "momentum_60_skip_1",
            "intraday_price_elasticity_ols",
            "r10_trend_band",
        ],
        "board_ratio_version": RULE_VERSION,
        "board_rule_source": "execution.market_rules.price_limit_ratio",
        "board_rule_effective_dates": {
            "chinext_reform": "2020-08-24",
            "beijing_30_pct": "2021-11-15",
        },
        "board_ratios_by_date": "date-aware main/STAR/ChiNext/Beijing rules from execution.market_rules.price_limit_ratio",
        "price_basis": "unadjusted_minute_ohlc_and_previous_close",
        "st_rule": "exclude using T-day point-in-time status transitions; never compute ST-specific limit ratio",
        "st_status_source_fingerprint": st_fingerprint,
        "listing_rule": f"exclude first {LISTING_INITIAL_SESSIONS} exchange sessions after Tushare list_date",
        "listing_reference_fingerprints": listing_fingerprints,
        "resumption_day": "normal_board_ratio",
        "input_root": str(input_root.resolve()),
        "input_files": [{"path": str(path.resolve()), "sha256": _sha256(path)} for path in paths],
        "trading_calendar_fingerprint": _sha256(trading_calendar_path),
        "forward_shadow_snapshot": shadow_snapshot,
        "audit": dict(audit),
        "outputs": outputs,
    }
    write_json(holdings_root / "manifest.json", manifest)
    return output_root


def generate_from_daily(
    daily_root: Path,
    output_root: Path,
    start: date,
    end: date,
    references_root: Path,
    status_path: Path,
    trading_calendar_path: Path,
    *,
    shadow_snapshot_root: Path | None = None,
    input_available_at: str | None = None,
) -> Path:
    """Generate from the project's minute-derived daily market conversion."""
    files = sorted(daily_root.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No converted daily market files under {daily_root}")
    if shadow_snapshot_root is not None or input_available_at is not None:
        raise ValueError("Forward shadow snapshots require the raw PIT minute input mode")
    events: dict[tuple[int, int], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    availability: dict[str, set[date]] = defaultdict(set)
    audit = defaultdict(int)
    source_files = []
    listing_dates, listing_fingerprints = _load_listing_dates(references_root)
    st_timeline, st_fingerprint = _load_st_timeline(status_path)
    benchmark_path = daily_root / "000300.csv"
    if not benchmark_path.is_file():
        raise FileNotFoundError(f"Missing converted CSI 300 calendar: {benchmark_path}")
    calendar = _load_trading_calendar(trading_calendar_path)
    for path in files:
        symbol = path.stem[:6].zfill(6)
        source_files.append({"path": str(path.resolve()), "sha256": _sha256(path)})
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
        if not rows:
            continue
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
            if day < date(start.year - 1, 1, 1) or day > end:
                continue
            age = _listing_age(calendar, listing_dates, symbol, day)
            if age is None or age < LISTING_INITIAL_SESSIONS:
                audit["listing_initial_excluded_stock_days"] += 1
                continue
            st_status = _st_status_on(st_timeline, symbol, day)
            if st_status is None:
                audit["missing_st_status_stock_days"] += 1
                continue
            if st_status:
                audit["st_excluded_stock_days"] += 1
                continue
            if pre_close <= 0 or close <= 0 or high <= 0:
                continue
            board, ratio = _board_ratio(symbol, day)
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
                        "rule_version": RULE_VERSION,
                    }
                )
                audit["closed_limit_up_events"] += 1
    holdings_root = output_root / "recall"
    for route in ROUTE_NAMES:
        (holdings_root / "holdings" / route).mkdir(parents=True, exist_ok=True)
    signal_days = [day for day in calendar if start <= day <= end]
    for day in signal_days:
        same, other = _event_stats(events, day.year, day.month)
        same = {
            symbol: values
            for symbol, values in same.items()
            if day in availability.get(symbol, set())
            and _listing_age(calendar, listing_dates, symbol, day) is not None
            and _listing_age(calendar, listing_dates, symbol, day) >= LISTING_INITIAL_SESSIONS
            and _st_status_on(st_timeline, symbol, day) is False
        }
        other = {
            symbol: values
            for symbol, values in other.items()
            if day in availability.get(symbol, set())
            and _listing_age(calendar, listing_dates, symbol, day) is not None
            and _listing_age(calendar, listing_dates, symbol, day) >= LISTING_INITIAL_SESSIONS
            and _st_status_on(st_timeline, symbol, day) is False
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
        {"name": route, "status": "exploratory", "version": ROUTE_VERSION} for route in ROUTE_NAMES
    ]
    write_json(holdings_root / "factor_catalog.json", catalog)
    outputs["factor_catalog.json"] = _sha256(holdings_root / "factor_catalog.json")
    conversion = daily_root.parent / "pit_conversion_manifest.json"
    if not conversion.is_file():
        raise FileNotFoundError(f"Missing PIT daily-conversion manifest: {conversion}")
    manifest = {
        "schema_version": 2,
        "stage": "stage1",
        "status": "complete",
        "run_id": output_root.name,
        "route": "r21_same_month_limit_up",
        "route_version": ROUTE_VERSION,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_routes_available": [
            "momentum_60_skip_1",
            "intraday_price_elasticity_ols",
            "r10_trend_band",
        ],
        "board_ratio_version": RULE_VERSION,
        "board_rule_source": "execution.market_rules.price_limit_ratio",
        "board_rule_effective_dates": {
            "chinext_reform": "2020-08-24",
            "beijing_30_pct": "2021-11-15",
        },
        "board_ratios_by_date": "date-aware main/STAR/ChiNext/Beijing rules from execution.market_rules.price_limit_ratio",
        "price_basis": "minute_derived_unadjusted_daily_ohlc",
        "st_rule": "exclude using T-day point-in-time status transitions; never compute ST-specific limit ratio",
        "st_status_source_fingerprint": st_fingerprint,
        "listing_rule": f"exclude first {LISTING_INITIAL_SESSIONS} exchange sessions after Tushare list_date",
        "listing_reference_fingerprints": listing_fingerprints,
        "resumption_day": "normal_board_ratio",
        "input_files": source_files
        + [
            {"path": str(conversion.resolve()), "sha256": _sha256(conversion)},
            {"path": str(status_path.resolve()), "sha256": st_fingerprint},
            {
                "path": str(trading_calendar_path.resolve()),
                "sha256": _sha256(trading_calendar_path),
            },
            *listing_fingerprints,
        ],
        "audit": {**dict(audit), "signal_days": len(signal_days), "daily_files": len(files)},
        "outputs": outputs,
    }
    write_json(holdings_root / "manifest.json", manifest)
    return output_root


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--daily-root", type=Path)
    parser.add_argument("--references-root", type=Path, required=True)
    parser.add_argument("--st-status", type=Path, required=True)
    parser.add_argument("--trading-calendar", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--shadow-snapshot-root",
        type=Path,
        help="Persist the raw one-day PIT input and metadata before a forward shadow run",
    )
    parser.add_argument(
        "--input-available-at", help="Timezone-aware observed input availability timestamp"
    )
    parser.add_argument(
        "--availability-evidence",
        choices=(
            "upstream_receive_log",
            "local_file_mtime",
            "local_file_mtime_with_success_log",
        ),
        help="Evidence source for the input availability timestamp",
    )
    parser.add_argument(
        "--current-partition",
        type=Path,
        help="Current-day minute partition outside the history root",
    )
    parser.add_argument("--start", type=date.fromisoformat, default=date(2021, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025, 12, 31))
    args = parser.parse_args(argv)
    if args.daily_root:
        generate_from_daily(
            args.daily_root,
            args.output,
            args.start,
            args.end,
            args.references_root,
            args.st_status,
            args.trading_calendar,
            shadow_snapshot_root=args.shadow_snapshot_root,
            input_available_at=args.input_available_at,
        )
    else:
        generate(
            args.input,
            args.output,
            args.start,
            args.end,
            args.references_root,
            args.st_status,
            args.trading_calendar,
            shadow_snapshot_root=args.shadow_snapshot_root,
            input_available_at=args.input_available_at,
            availability_evidence=args.availability_evidence,
            current_partition_path=args.current_partition,
        )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
