"""Run and evaluate the frozen R-10 multi-period discount recall routes."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, deque
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
import uuid

import numpy as np

from recall.recall_multi_period_discount import (
    DISCOUNT_ROUTE,
    MAIN_ROUTE,
    ROUTE_ID,
    ROUTE_VERSION,
    TREND_ROUTE,
    score_routes,
)

from .incremental_evaluation import evaluate_incremental_recall
from .intraday_price_elasticity_audit import SLOT_INDEX, _loads, _partitions
from .label_evaluation import evaluate_outputs
from .multi_route_metrics import compute as write_recall_report
from .sell_pressure_research import (
    _eligible_stock,
    _reference_inputs,
    _stock_age,
)
from .storage import ArtifactManifest, fingerprint, read_git_provenance, write_csv, write_json

ROUTES = (TREND_ROUTE, DISCOUNT_ROUTE, MAIN_ROUTE)
DEFAULT_BUDGETS = (100, 200, 300, 500)
HISTORY_SLOTS = 676
MINUTE_SLOTS = 236


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_record(record: dict, trade_day: date) -> dict:
    info = record.get("i") or {}
    day = trade_day.strftime("%Y%m%d")
    close = np.full(MINUTE_SLOTS, np.nan)
    high = np.full(MINUTE_SLOTS, np.nan)
    low = np.full(MINUTE_SLOTS, np.nan)
    valid = np.zeros(MINUTE_SLOTS, dtype=bool)
    duplicate = np.zeros(MINUTE_SLOTS, dtype=bool)
    for row in record.get("d") or []:
        if len(row) < 7:
            continue
        stamp = str(row[0])
        if len(stamp) != 14 or not stamp.isdigit() or stamp[:8] != day or stamp[12:] != "00":
            continue
        slot = SLOT_INDEX.get(stamp[8:12])
        if slot is None:
            continue
        if valid[slot] or duplicate[slot]:
            duplicate[slot] = True
            continue
        try:
            op, cls, hi, lo, volume = (float(row[index]) for index in (1, 2, 3, 4, 5))
        except (TypeError, ValueError, OverflowError):
            continue
        if not all(np.isfinite(value) and value > 0 for value in (op, cls, hi, lo)):
            continue
        if hi < max(op, cls) or lo > min(op, cls) or hi < lo:
            continue
        if not np.isfinite(volume) or volume <= 0:
            continue
        close[slot], high[slot], low[slot] = cls, hi, lo
        valid[slot] = True
    certified = (
        info.get("trade_date") == day
        and info.get("feature_frequency") == "daily"
        and info.get("feature_cutoff") == "after_close"
        and info.get("front_adjusted") is False
        and info.get("adjustment_basis_uses_future_actions") is False
    )
    if not certified:
        close[:] = high[:] = low[:] = np.nan
        valid[:] = False
    if duplicate.any():
        close[:] = high[:] = low[:] = np.nan
        valid[:] = False
    return {
        "info": info,
        "close": close,
        "high": high,
        "low": low,
        "valid": valid,
        "duplicate": bool(duplicate.any()),
    }


def _write_holding(root: Path, day: date, route: str, rows: list[tuple[str, float]]) -> None:
    path = root / "holdings" / route / f"{day:%Y%m%d}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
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
        for rank, (symbol, score) in enumerate(rows, 1):
            writer.writerow(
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


def _copy_baseline(source_root: Path, destination_root: Path, dates: list[date]) -> None:
    source = source_root / "recall" / "holdings"
    for route in ("momentum_60_skip_1", "intraday_price_elasticity_ols"):
        target = destination_root / "holdings" / route
        for day in dates:
            source_file = source / route / f"{day:%Y%m%d}.csv"
            if not source_file.is_file():
                raise FileNotFoundError(f"Missing baseline holding: {source_file}")
            target.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_file, target / source_file.name)


def run_research(
    input_root: Path,
    references_root: Path,
    dataset_root: Path,
    baseline_root: Path,
    output_root: Path,
    start: date,
    end: date,
    *,
    timeout_seconds: float = 10800,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
) -> Path:
    if end < start or timeout_seconds <= 0:
        raise ValueError("date range and timeout must be positive and ordered")
    if not budgets or any(budget <= 0 or budget > 500 for budget in budgets):
        raise ValueError("budgets must be within 1..500")
    roots = [
        Path(value).resolve()
        for value in (input_root, references_root, dataset_root, baseline_root)
    ]
    input_root, references_root, dataset_root, baseline_root = roots
    manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("dataset_version") != "v2":
        raise ValueError("R-10 requires the shared v2 evaluation dataset")
    paths, dates = _partitions(input_root)
    date_index = {day: index for index, day in enumerate(dates)}
    signal_dates = [day for day in dates if start <= day <= end]
    if not signal_dates:
        raise FileNotFoundError("No PIT partitions overlap the requested date range")
    listing_dates, _, reference_records = _reference_inputs(references_root)
    config = {
        "strategy": ROUTE_ID,
        "route_versions": {route: ROUTE_VERSION for route in ROUTES},
        "start": start.isoformat(),
        "end": end.isoformat(),
        "continuous_sessions": (("09:31", "11:30"), ("13:01", "14:56")),
        "closing_auction_excluded_from": "14:57",
        "history_slots": HISTORY_SLOTS,
        "minimum_valid_slots": 180,
        "minimum_coverage": 0.95,
        "maximum_gap": 5,
        "pivot_radius": 5,
        "discount_zone": [0.50, 0.70],
        "discount_center": 0.618,
        "candidate_rule": "descending, max 100, no fill",
        "merged_candidate_cap": 500,
        "budgets": budgets,
        "future_labels_used_for_candidates": False,
    }
    run_id = f"{ROUTE_ID}_{start:%Y%m%d}_{end:%Y%m%d}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{fingerprint(config)[:8]}"
    final_root = output_root.resolve() / run_id
    if final_root.exists():
        raise FileExistsError(final_root)
    building_root = final_root.with_name(f"{final_root.name}.building-{uuid.uuid4().hex[:8]}")
    recall_root = building_root / "recall"
    recall_root.mkdir(parents=True)
    signal_set = set(signal_dates)
    history: dict[str, deque[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    last_seen: dict[str, int] = {}
    coverage_rows: list[dict] = []
    diagnostic_rows: list[dict] = []
    input_records = list(reference_records)
    started = time.monotonic()
    deadline = started + timeout_seconds
    try:
        first = max(0, date_index[signal_dates[0]] - 4)
        for position in range(first, date_index[signal_dates[-1]] + 1):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"R-10 research exceeded {timeout_seconds} seconds")
            day, path = dates[position], paths[position]
            current: dict[str, dict] = {}
            scores = {route: {} for route in ROUTES}
            day_diagnostics: dict[str, dict] = {}
            day_rejected = Counter()
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    digest.update(line)
                    payload = _loads(line)
                    for symbol, record in payload.items():
                        if len(symbol) != 6 or not symbol.isdigit():
                            continue
                        parsed = _parse_record(record, day)
                        current[symbol] = parsed
                        item = history.setdefault(symbol, deque(maxlen=3))
                        previous = last_seen.get(symbol)
                        if previous is not None and position - previous > 1:
                            item.clear()
                        item.append((parsed["close"], parsed["high"], parsed["low"]))
                        age = _stock_age(symbol, position, dates, listing_dates)
                        eligible, reason = _eligible_stock(
                            symbol, parsed["info"], parsed["info"].get("post_close", {}), age
                        )
                        if day not in signal_set or not eligible:
                            if day in signal_set and not eligible:
                                day_rejected[reason] += 1
                            last_seen[symbol] = position
                            continue
                        if parsed["duplicate"]:
                            day_rejected["duplicate_minute"] += 1
                            last_seen[symbol] = position
                            continue
                        if len(item) < 3:
                            day_rejected["insufficient_minute_history"] += 1
                            last_seen[symbol] = position
                            continue
                        close_hist = np.concatenate([part[0] for part in item])[-HISTORY_SLOTS:]
                        high_hist = np.concatenate([part[1] for part in item])[-HISTORY_SLOTS:]
                        low_hist = np.concatenate([part[2] for part in item])[-HISTORY_SLOTS:]
                        if len(close_hist) < HISTORY_SLOTS:
                            day_rejected["insufficient_minute_history"] += 1
                            last_seen[symbol] = position
                            continue
                        result = score_routes(
                            close_hist,
                            high_hist,
                            low_hist,
                            parsed["close"],
                            parsed["high"],
                            parsed["low"],
                        )
                        for route, scored in result.items():
                            if np.isfinite(scored.score):
                                scores[route][symbol] = scored.score
                            elif scored.reject_reason:
                                day_rejected[scored.reject_reason] += 1
                            if np.isfinite(scored.score):
                                day_diagnostics.setdefault(symbol, {})[route] = scored
                        last_seen[symbol] = position
            if day in signal_set:
                for route, values in scores.items():
                    ranked = sorted(values.items(), key=lambda row: (-row[1], row[0]))[:100]
                    _write_holding(recall_root, day, route, ranked)
                    for symbol, _ in ranked:
                        scored = day_diagnostics[symbol][route]
                        diagnostic_rows.append(
                            {
                                "date": day.isoformat(),
                                "symbol": symbol,
                                "route": route,
                                "score": scored.score,
                                "trend_strength": scored.trend_strength,
                                "drawdown_fraction": scored.drawdown_fraction,
                                "swing_low": scored.swing_low,
                                "swing_high": scored.swing_high,
                                "swing_low_index": scored.swing_low_index,
                                "swing_high_index": scored.swing_high_index,
                                "pivot_confirmed_index": scored.pivot_confirmed_index,
                                "reject_reason": scored.reject_reason,
                            }
                        )
                coverage_rows.append(
                    {
                        "signal_date": day.isoformat(),
                        "trend_scored": len(scores[TREND_ROUTE]),
                        "discount_scored": len(scores[DISCOUNT_ROUTE]),
                        "main_scored": len(scores[MAIN_ROUTE]),
                        "rejected_total": sum(day_rejected.values()),
                        "rejected_reasons": json.dumps(dict(day_rejected), ensure_ascii=False),
                    }
                )
            input_records.append(
                {"date": day.isoformat(), "path": str(path), "sha256": digest.hexdigest()}
            )
        _copy_baseline(baseline_root, recall_root, signal_dates)
        write_csv(
            recall_root / "coverage.csv",
            [
                "signal_date",
                "trend_scored",
                "discount_scored",
                "main_scored",
                "rejected_total",
                "rejected_reasons",
            ],
            coverage_rows,
        )
        write_csv(
            recall_root / "candidate_diagnostics.csv",
            list(diagnostic_rows[0]) if diagnostic_rows else ["date"],
            diagnostic_rows,
        )
        factor_catalog = [
            {"name": route, "version": ROUTE_VERSION, "status": "exploratory", "backtests": {}}
            for route in (*ROUTES, "momentum_60_skip_1", "intraday_price_elasticity_ols")
        ]
        write_json(recall_root / "factor_catalog.json", factor_catalog)
        write_json(recall_root / "research_definition.json", config | {"dataset_version": "v2"})
        provenance = read_git_provenance(Path(__file__).resolve().parents[3])
        artifact = ArtifactManifest(
            stage="stage1",
            run_id=run_id,
            stage_root=recall_root,
            config_fingerprint=fingerprint(config),
            data_fingerprint=fingerprint(input_records),
            code_fingerprint=fingerprint({"module": _sha256(Path(__file__).resolve())}),
            configuration=config,
            input_files=input_records,
            git_commit=provenance.get("git_commit"),
            git_worktree_dirty=provenance.get("git_worktree_dirty"),
        )
        for output in sorted(recall_root.rglob("*")):
            if output.is_file() and output.name != "manifest.json":
                artifact.track(output)
        artifact.write()
        building_root.rename(final_root)
        evaluations = {
            route: str(
                evaluate_outputs(
                    final_root / "recall",
                    dataset_root,
                    recall_top_n=100,
                    output_root=final_root / "evaluations" / route,
                )
            )
            for route in ROUTES
        }
        incremental = {
            route: str(
                evaluate_incremental_recall(
                    final_root / "recall",
                    dataset_root,
                    output_root=final_root / "evaluations" / route / "incremental_v2",
                    strategies=(route,),
                    baseline_routes=("momentum_60_skip_1", "intraday_price_elasticity_ols"),
                    top_k=100,
                    budgets=budgets,
                    block_length=20,
                    bootstrap_iterations=2000,
                    random_seed=20261219,
                )
            )
            for route in ROUTES
        }
        report = write_recall_report(
            final_root,
            final_root / "evaluations" / "recall_report.csv",
            dataset_root=dataset_root,
            baseline_routes=("momentum_60_skip_1", "intraday_price_elasticity_ols"),
            added_routes=tuple(ROUTES),
            seed=20261219,
        )
        summary = {
            "recall_report": str(report.with_suffix(".html")),
            "run_id": run_id,
            "status": "complete",
            "recall_root": str(final_root / "recall"),
            "single_route_evaluations": evaluations,
            "incremental_evaluations": incremental,
            "baseline_routes": ["momentum_60_skip_1", "intraday_price_elasticity_ols"],
            "labels_used_after_candidates_frozen": True,
            "elapsed_seconds": round(time.monotonic() - started, 2),
        }
        write_json(final_root / "run_summary.json", summary)
        return final_root
    except BaseException as exc:
        if building_root.exists():
            write_json(building_root / "FAILED.json", {"status": "failed", "error": str(exc)})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--references-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("output/recall_pipeline/multi_period_discount/runs"),
    )
    parser.add_argument("--start", type=date.fromisoformat, default=date(2021, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025, 12, 31))
    parser.add_argument("--timeout-seconds", type=float, default=10800)
    args = parser.parse_args()
    print(
        run_research(
            args.input_root,
            args.references_root,
            args.dataset_root,
            args.baseline_root,
            args.output_root,
            args.start,
            args.end,
            timeout_seconds=args.timeout_seconds,
        )
    )


if __name__ == "__main__":
    main()
