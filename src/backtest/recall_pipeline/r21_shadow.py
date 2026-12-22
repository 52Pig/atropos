"""Run a label-free, one-day R-21 forward-shadow candidate capture."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    import orjson
except ImportError:  # pragma: no cover
    orjson = None

from .r21_same_month_limit_up import _load_trading_calendar, generate


def _today_partition(input_root: Path, today: date) -> Path:
    path = input_root / f"hs_quant_base_{today:%Y%m%d}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Today's minute partition is missing: {path}")
    return path


def _append_current_status(status_path: Path, partition: Path, today: date) -> int:
    latest: dict[str, bool] = {}
    seen_today: dict[str, bool] = {}
    if status_path.is_file():
        with status_path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                symbol = str(row["symbol"]).zfill(6)
                is_st = row["is_st"].strip().lower() == "true"
                latest[symbol] = is_st
                if row["date"] == today.isoformat():
                    seen_today[symbol] = is_st
    additions = []
    with partition.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            payload = orjson.loads(line) if orjson else json.loads(line)
            for raw_symbol, record in payload.items():
                symbol = str(raw_symbol)[:6].zfill(6)
                name = str((record.get("i") or {}).get("name") or "").upper()
                is_st = "ST" in name
                if symbol in seen_today and seen_today[symbol] != is_st:
                    raise ValueError(f"Conflicting same-day PIT ST state for {symbol} on {today}")
                if symbol not in seen_today and latest.get(symbol) != is_st:
                    additions.append((symbol, today.isoformat(), is_st))
    if not status_path.exists():
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text("symbol,date,is_st\n", encoding="utf-8")
    if additions:
        with status_path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerows(additions)
    return len(additions)


def _has_success_log(log_path: Path) -> bool:
    if not log_path.is_file():
        return False
    raw = log_path.read_bytes()
    encoding = "utf-16-le" if raw[:200].count(b"\x00") > 20 else "utf-8-sig"
    text = raw.decode(encoding, errors="replace")
    return "wrote " in text and " stocks; " in text and " with minute bars" in text


def run_shadow(
    *,
    input_root: Path,
    current_partition_root: Path,
    references_root: Path,
    source_status_path: Path,
    calendar_path: Path,
    output_root: Path,
    today: date | None = None,
) -> Path | None:
    signal_day = today or datetime.now(ZoneInfo("Asia/Shanghai")).date()
    if signal_day not in set(_load_trading_calendar(calendar_path)):
        return None
    minute_partition = _today_partition(current_partition_root, signal_day)
    state_root = output_root / "state"
    status_path = state_root / "point_in_time_status.csv"
    if not status_path.exists():
        if not source_status_path.is_file():
            raise FileNotFoundError(
                f"Historical PIT ST transition source is missing: {source_status_path}"
            )
        state_root.mkdir(parents=True, exist_ok=True)
        status_path.write_bytes(source_status_path.read_bytes())
    status_additions = _append_current_status(status_path, minute_partition, signal_day)
    file_time = datetime.fromtimestamp(minute_partition.stat().st_mtime, timezone.utc)
    run_id = f"{signal_day:%Y%m%d}_{datetime.now(timezone.utc):%H%M%S}Z"
    run_root = output_root / "runs" / run_id
    snapshot_root = output_root / "snapshots" / run_id
    log_path = (
        minute_partition.parent.parent
        / "scheduler"
        / "logs"
        / f"quant-minute-{signal_day:%Y%m%d}-retry.log"
    )
    evidence = "local_file_mtime"
    if _has_success_log(log_path):
        evidence = "local_file_mtime_with_success_log"
    run_root.parent.mkdir(parents=True, exist_ok=True)
    result = generate(
        input_root,
        run_root,
        signal_day,
        signal_day,
        references_root,
        status_path,
        calendar_path,
        shadow_snapshot_root=snapshot_root,
        input_available_at=file_time.isoformat(),
        availability_evidence=evidence,
        current_partition_path=minute_partition,
    )
    manifest_path = result / "recall" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["shadow_status_rows_added"] = status_additions
    manifest["availability_evidence_source"] = (
        str(log_path) if evidence.endswith("success_log") else "filesystem mtime"
    )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--current-partition-root", type=Path, required=True)
    parser.add_argument("--references-root", type=Path, required=True)
    parser.add_argument("--source-status", type=Path, required=True)
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_shadow(
        input_root=args.input_root,
        current_partition_root=args.current_partition_root,
        references_root=args.references_root,
        source_status_path=args.source_status,
        calendar_path=args.calendar,
        output_root=args.output_root,
    )
    print(
        result
        if result
        else f"No CSI 300 trading session on {datetime.now(ZoneInfo('Asia/Shanghai')).date()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
