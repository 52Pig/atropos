"""Prepare raw daily bars and dated adjustment factors from PIT minute partitions."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import logging
import re
import argparse
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import math

try:
    import orjson
except ImportError:
    orjson = None


logger = logging.getLogger("pit_daily_conversion")


def parse_trade_date(value: str) -> date:
    return date(int(value[:4]), int(value[4:6]), int(value[6:8]))


def daily_bar(record: dict, trade_day: date) -> tuple[list[float], dict]:
    info = record["i"]
    minute_bars = record["d"]
    if not minute_bars:
        raise ValueError("empty minute series")
    weight = float(info["adjustment_weight"])
    if weight <= 0 or not info.get("adjustment_weight"):
        raise ValueError("missing or invalid point-in-time adjustment weight")
    if info.get("front_adjusted") is not False:
        raise ValueError("minute prices must use the historical backward-adjustment basis")
    if info.get("adjustment_basis_uses_future_actions") is not False:
        raise ValueError("adjustment basis does not certify no future actions")
    if info.get("trade_date") != trade_day.strftime("%Y%m%d"):
        raise ValueError("metadata trade date disagrees with partition date")

    opens = [float(row[1]) for row in minute_bars]
    closes = [float(row[2]) for row in minute_bars]
    highs = [float(row[3]) for row in minute_bars]
    lows = [float(row[4]) for row in minute_bars]
    volume_lots = sum(float(row[5]) for row in minute_bars)
    amount_ten_thousands = sum(float(row[6]) for row in minute_bars)
    normalized_weight = 1.0 / weight
    post_close = info.get("post_close", {})
    reference_volume = post_close.get("daily_volume")
    if reference_volume is not None and abs(volume_lots - float(reference_volume)) > 0.5:
        raise ValueError("minute volume sum disagrees with post-close reference")
    reference_amount = post_close.get("daily_amount")
    if reference_amount is not None and abs(amount_ten_thousands - float(reference_amount)) > 0.02:
        raise ValueError("minute amount sum disagrees with post-close reference")
    values = [
        opens[0] * normalized_weight,
        max(highs) * normalized_weight,
        min(lows) * normalized_weight,
        closes[-1] * normalized_weight,
        volume_lots * 100,
        amount_ten_thousands * 10_000,
        weight,
        float(info.get("post_close", {}).get("pre_close") or 0.0) * normalized_weight,
    ]

    for output_name, metadata_name, observed in zip(
        ("open", "high", "low", "close"),
        ("bar_open", "bar_high", "bar_low", "bar_close"),
        values[:4],
    ):
        reference = post_close.get(metadata_name)
        if reference is not None and abs(observed / normalized_weight - float(reference)) > 0.02:
            raise ValueError(f"minute {output_name} disagrees with post-close reference")
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("non-finite or negative daily values")
    if (
        values[2] > min(values[0], values[3]) + 0.001
        or values[1] < max(values[0], values[3]) - 0.001
    ):
        raise ValueError("invalid OHLC ordering")
    return values, info


def verify_samples(partitions: list[Path]) -> None:
    sample_indices = sorted({0, len(partitions) // 2, len(partitions) - 1})
    for index in sample_indices:
        path = partitions[index]
        trade_day = parse_trade_date(path.stem[-8:])
        checked = 0
        with path.open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                records = orjson.loads(line) if orjson else json.loads(line)
                for record in records.values():
                    daily_bar(record, trade_day)
                    checked += 1
        logger.info("Preflight verified %d stock-days in %s", checked, path.name)


def write_market_inputs(
    input_root: Path,
    index_file: Path,
    output_root: Path,
    start: date,
    end: date,
    timeout_seconds: float = 7200,
) -> tuple[list[dict], int, int]:
    market_root = output_root / "daily_market"
    if market_root.exists() and any(market_root.iterdir()):
        raise FileExistsError(f"Daily market output already contains files: {market_root}")
    market_root.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_seconds
    partitions = sorted(
        path
        for year_dir in input_root.iterdir()
        if year_dir.is_dir()
        and year_dir.name.isdigit()
        and start.year <= int(year_dir.name) <= end.year
        for path in year_dir.glob("hs_quant_base_*.json")
        if start <= parse_trade_date(path.stem[-8:]) <= end
    )
    if not partitions:
        raise FileNotFoundError("No PIT partitions overlap the requested period")
    verify_samples(partitions)

    source_records = []
    total_stock_days = 0
    total_status_records = 0
    skipped_invalid_ohlc = 0
    known_st: dict[str, bool] = {}
    for partition_number, path in enumerate(partitions, start=1):
        if time.monotonic() > deadline:
            raise TimeoutError("PIT daily conversion exceeded its configured deadline")
        trade_day = parse_trade_date(path.stem[-8:])
        year_rows: dict[str, list[str]] = defaultdict(list)
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for line in stream:
                digest.update(line)
                if not line.strip():
                    continue
                records = orjson.loads(line) if orjson else json.loads(line)
                if not isinstance(records, dict):
                    raise ValueError(f"Expected an object per PIT line in {path}")
                for symbol, record in records.items():
                    if not re.fullmatch(r"\d{6}", symbol):
                        continue
                    try:
                        values, info = daily_bar(record, trade_day)
                    except ValueError as exc:
                        if str(exc) != "invalid OHLC ordering":
                            raise
                        skipped_invalid_ohlc += 1
                        logger.warning(
                            "Skipping invalid OHLC stock-day %s %s in %s",
                            trade_day,
                            symbol,
                            path.name,
                        )
                        continue
                    if values[4] <= 0:
                        continue
                    year_rows[symbol].append(
                        ",".join(
                            [trade_day.isoformat(), *(format(value, ".10g") for value in values)]
                        )
                        + "\n"
                    )
                    name = str(info.get("name") or "").upper()
                    is_st = "ST" in name
                    previous_st = known_st.get(symbol)
                    if previous_st is None or previous_st != is_st:
                        st_path = output_root / "point_in_time_status.csv"
                        write_status_row(
                            st_path, symbol, trade_day, is_st, total_status_records == 0
                        )
                        known_st[symbol] = is_st
                        total_status_records += 1
            source_records.append(
                {
                    "path": str(path.resolve()),
                    "size": path.stat().st_size,
                    "sha256": digest.hexdigest(),
                }
            )

        for symbol, rows in year_rows.items():
            stock_path = market_root / f"{symbol}.csv"
            with stock_path.open("a", encoding="utf-8", newline="") as output:
                if output.tell() == 0:
                    output.write("date,open,high,low,close,volume,amount,adj_factor,prev_close\n")
                output.writelines(rows)
        total_stock_days += sum(len(rows) for rows in year_rows.values())
        if (
            partition_number == 1
            or partition_number % 50 == 0
            or partition_number == len(partitions)
        ):
            message = (
                f"processed {partition_number}/{len(partitions)} PIT partitions, "
                f"stock_days={total_stock_days}, current={path.name}"
            )
            logger.info(message)
            print(message, flush=True)

    index_records = []
    with gzip.open(index_file, "rt", encoding="utf-8") as stream:
        for line in stream:
            payload = json.loads(line)
            record = payload["data"]
            trade_day = date.fromisoformat(record["datetime"][:10])
            if start <= trade_day <= end:
                index_records.append(
                    [
                        trade_day.isoformat(),
                        record["open"],
                        record["high"],
                        record["low"],
                        record["close"],
                        record.get("vol", 0),
                        record.get("amount", 0),
                        1.0,
                        "",
                    ]
                )
    if not index_records:
        raise RuntimeError("No CSI 300 daily bars overlap the requested period")
    partition_dates = {parse_trade_date(path.stem[-8:]).isoformat() for path in partitions}
    index_dates = [row[0] for row in index_records]
    if len(index_dates) != len(set(index_dates)) or index_dates != sorted(index_dates):
        raise ValueError("CSI 300 index dates must be unique and sorted")
    if set(index_dates) != partition_dates:
        raise ValueError("CSI 300 and PIT partition trading calendars do not match")
    with (market_root / "000300.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["date", "open", "high", "low", "close", "volume", "amount", "adj_factor", "prev_close"]
        )
        writer.writerows(index_records)
    source_records.append(
        {
            "path": str(index_file.resolve()),
            "size": index_file.stat().st_size,
            "sha256": hashlib.sha256(index_file.read_bytes()).hexdigest(),
        }
    )
    return source_records, total_stock_days, len(index_records), skipped_invalid_ohlc


def write_point_in_time_fundamentals(
    input_root: Path,
    output_root: Path,
    start: date,
    end: date,
    timeout_seconds: float = 7200,
) -> tuple[int, int]:
    """Write compact PIT market-cap and PE facts effective from the next session."""
    output_root.mkdir(parents=True, exist_ok=True)
    existing_outputs = [path for path in output_root.iterdir() if path.name != "conversion.log"]
    if existing_outputs:
        raise FileExistsError(f"Fundamentals output directory is not empty: {output_root}")
    deadline = time.monotonic() + timeout_seconds
    partitions = sorted(
        path
        for year_dir in input_root.iterdir()
        if year_dir.is_dir()
        and year_dir.name.isdigit()
        and max(2000, start.year - 1) <= int(year_dir.name) <= end.year
        for path in year_dir.glob("hs_quant_base_*.json")
    )
    session_dates = [parse_trade_date(path.stem[-8:]) for path in partitions]
    if len(session_dates) != len(set(session_dates)) or session_dates != sorted(session_dates):
        raise ValueError("PIT fundamentals partitions must have unique sorted dates")
    effective_dates = {
        session_dates[index]: session_dates[index + 1]
        for index in range(len(session_dates) - 1)
        if start <= session_dates[index + 1] <= end
    }
    if not effective_dates:
        raise FileNotFoundError(
            "No PIT partitions provide next-session facts for the requested period"
        )

    source_records = []
    written_rows = 0
    total_market_cap_rows = 0
    for partition_number, path in enumerate(partitions, start=1):
        source_day = parse_trade_date(path.stem[-8:])
        available_day = effective_dates.get(source_day)
        if available_day is None:
            continue
        output_path = output_root / f"{available_day:%Y%m%d}.csv"
        with (
            path.open("rb") as source,
            output_path.open("w", encoding="utf-8", newline="") as output,
        ):
            digest = hashlib.sha256()
            writer = csv.writer(output)
            writer.writerow(["symbol", "date", "market_cap", "total_market_cap", "pe_ratio"])
            for line in source:
                digest.update(line)
                if not line.strip():
                    continue
                stock_records = orjson.loads(line) if orjson else json.loads(line)
                for symbol, record in stock_records.items():
                    if not re.fullmatch(r"\d{6}", symbol):
                        continue
                    info = record.get("i", {})
                    post_close = info.get("post_close", {})
                    if info.get("trade_date") != source_day.strftime("%Y%m%d"):
                        raise ValueError(f"PIT fundamentals date mismatch in {path}: {symbol}")
                    coverage = post_close.get("daily_basic_coverage", {})
                    if (
                        info.get("daily_feature_availability") != "next_trading_day_or_later"
                        or post_close.get("daily_basic_available") is not True
                        or coverage.get("supplemental_field_groups", {}).get(
                            "ts_code,trade_date,pe_ttm,total_mv,circ_mv"
                        )
                        != "available"
                    ):
                        continue
                    circ_mv = post_close.get("circ_mv")
                    total_mv = post_close.get("total_mv")
                    pe_ttm = post_close.get("pe_ttm")
                    if circ_mv is None or pe_ttm is None:
                        continue
                    market_cap = float(circ_mv) * 100_000_000
                    total_market_cap = (
                        float(total_mv) * 100_000_000 if total_mv is not None else None
                    )
                    pe_ratio = float(pe_ttm)
                    if not math.isfinite(market_cap) or market_cap <= 0:
                        continue
                    if total_market_cap is not None and (
                        not math.isfinite(total_market_cap) or total_market_cap <= 0
                    ):
                        total_market_cap = None
                    if not math.isfinite(pe_ratio):
                        continue
                    writer.writerow(
                        [symbol, available_day.isoformat(), market_cap, total_market_cap, pe_ratio]
                    )
                    written_rows += 1
                    total_market_cap_rows += int(total_market_cap is not None)
        source_records.append(
            {
                "source_path": str(path.resolve()),
                "source_date": source_day.isoformat(),
                "effective_date": available_day.isoformat(),
                "size": path.stat().st_size,
                "sha256": digest.hexdigest(),
            }
        )
        if (
            partition_number == 1
            or partition_number % 100 == 0
            or partition_number == len(partitions)
        ):
            logger.info(
                "Prepared PIT valuation source partition %d/%d for %s",
                partition_number,
                len(partitions),
                available_day,
            )
        if time.monotonic() > deadline:
            raise TimeoutError("PIT fundamentals preparation exceeded its configured deadline")

    manifest = {
        "schema_version": 1,
        "source": str(input_root.resolve()),
        "period": [start.isoformat(), end.isoformat()],
        "availability_rule": "post-close fields become usable on the next observed PIT trading partition",
        "fields": {
            "market_cap": "post_close.circ_mv * 100000000 CNY; free-float market capitalization",
            "total_market_cap": "post_close.total_mv * 100000000 CNY; total market capitalization",
            "pe_ratio": "post_close.pe_ttm; TTM P/E",
            "source_availability": "metadata daily_feature_availability=next_trading_day_or_later",
            "source_validation": "daily_basic_available and supplemental_field_groups source availability",
        },
        "provider_revision_history_verified": False,
        "partitions": source_records,
        "rows": written_rows,
        "total_market_cap_rows": total_market_cap_rows,
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return len(source_records), written_rows


def write_corporate_actions(source_path: Path, output_root: Path, start: date, end: date) -> int:
    """Export historical per-share distributions from the TDX source snapshot."""
    action_path = output_root / "corporate_actions.csv"
    count = 0
    with (
        action_path.open("w", encoding="utf-8", newline="") as output,
        gzip.open(source_path, "rt", encoding="utf-8") as source,
    ):
        writer = csv.writer(output)
        writer.writerow(
            [
                "symbol",
                "ex_date",
                "action_type",
                "cash_dividend",
                "share_dividend",
                "split_ratio",
                "rights_price",
                "rights_ratio",
            ]
        )
        seen = set()
        for line in source:
            record = json.loads(line)["data"]
            symbol = record["code"]
            for row in record["rows"]:
                day = date.fromisoformat(row["date"][:10])
                if row["category"] != 1 or not start <= day <= end:
                    continue
                cash = float(row.get("fenhong") or 0)
                shares = float(row.get("songzhuangu") or 0)
                rights = float(row.get("peigu") or 0)
                rights_price = float(row.get("peigujia") or 0)
                if not (cash or shares or rights):
                    continue
                key = (symbol, day)
                if key in seen:
                    raise ValueError(f"Duplicate corporate action: {key}")
                seen.add(key)
                action_type = "rights" if rights else "bonus" if shares else "cash_dividend"
                writer.writerow(
                    [symbol, day.isoformat(), action_type, cash, shares, 1.0, rights_price, rights]
                )
                count += 1
    return count


def write_status_row(path: Path, symbol: str, trade_day: date, is_st: bool, first: bool) -> None:
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        if first:
            writer.writerow(["symbol", "date", "is_st"])
        writer.writerow([symbol, trade_day.isoformat(), str(is_st).lower()])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--benchmark-input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--timeout-seconds", type=float, default=7200)
    parser.add_argument("--actions-only", type=Path)
    parser.add_argument(
        "--fundamentals-only",
        action="store_true",
        help="Export compact next-session market cap and PE TTM facts without rebuilding daily bars",
    )
    arguments = parser.parse_args()
    if arguments.end < arguments.start or arguments.timeout_seconds <= 0:
        parser.error("end must follow start and timeout must be positive")
    arguments.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=arguments.output / "conversion.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if arguments.fundamentals_only:
        partition_count, row_count = write_point_in_time_fundamentals(
            arguments.input,
            arguments.output,
            arguments.start,
            arguments.end,
            arguments.timeout_seconds,
        )
        print(
            f"Prepared {row_count} PIT fundamentals rows from {partition_count} source partitions",
            flush=True,
        )
    elif arguments.actions_only:
        action_count = write_corporate_actions(
            arguments.actions_only, arguments.output, arguments.start, arguments.end
        )
        print(f"Exported {action_count} dated corporate actions", flush=True)
    else:
        source_records, stock_days, benchmark_days, skipped_invalid_ohlc = write_market_inputs(
            arguments.input,
            arguments.benchmark_input,
            arguments.output,
            arguments.start,
            arguments.end,
            arguments.timeout_seconds,
        )
        manifest = {
            "source": str(arguments.input),
            "period": [arguments.start.isoformat(), arguments.end.isoformat()],
            "conversion": {
                "minute_fields": [
                    "timestamp",
                    "open",
                    "close",
                    "high",
                    "low",
                    "volume_lots",
                    "amount_10000_cny",
                ],
                "adjustment_weight": "per-date post-close point-in-time weight with future_actions=false",
                "raw_price": "minute_price / adjustment_weight",
                "adj_factor": "adjustment_weight",
                "volume_multiplier": 100,
                "amount_multiplier": 10_000,
                "benchmark": str(arguments.benchmark_input),
            },
            "partitions": source_records,
            "stock_days": stock_days,
            "benchmark_days": benchmark_days,
            "skipped_invalid_ohlc_stock_days": skipped_invalid_ohlc,
        }
        manifest_path = arguments.output / "pit_conversion_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        logger.info(
            "Conversion complete: stock_days=%d benchmark_days=%d", stock_days, benchmark_days
        )
        print(
            f"Conversion complete: stock_days={stock_days}, benchmark_days={benchmark_days}",
            flush=True,
        )


if __name__ == "__main__":
    main()
