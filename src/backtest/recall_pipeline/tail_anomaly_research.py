"""Build and evaluate R-11 tail price/amount anomaly routes."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, deque
from datetime import date, datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import uuid

from recall.recall_tail_anomaly import HISTORY_DAYS, compute_current_features, compute_scores

from .incremental_evaluation import evaluate_incremental_recall
from .intraday_price_elasticity_audit import _loads, _partitions
from .label_evaluation import evaluate_outputs
from .multi_route_metrics import compute as compute_multi_route_report
from .sell_pressure_research import _eligible_stock, _reference_inputs, _stock_age
from .storage import ArtifactManifest, fingerprint, read_git_provenance, write_csv, write_json

ROUTES = (
    "r11_tail_activity",
    "r11_tail_response",
    "r11_tail_stable_response",
    "r11_tail_amount_control",
)
BASELINE_ROUTES = ("momentum_60_skip_1", "intraday_price_elasticity_ols", "r10_trend_band")
ROUTE_VERSION = "0.1.0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_holdings(root: Path, day: date, route: str, rows: list[tuple[str, float]]) -> None:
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
    for route in BASELINE_ROUTES:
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
) -> Path:
    if end < start or timeout_seconds <= 0:
        raise ValueError("invalid date range or timeout")
    input_root, references_root, dataset_root, baseline_root = map(
        Path.resolve, (input_root, references_root, dataset_root, baseline_root)
    )
    dataset_manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    if dataset_manifest.get("dataset_version") != "v2":
        raise ValueError("R-11 requires the shared v2 evaluation dataset")
    paths, dates = _partitions(input_root)
    date_index = {day: index for index, day in enumerate(dates)}
    signal_dates = [day for day in dates if start <= day <= end]
    listing_dates, _, reference_records = _reference_inputs(references_root)
    config = {
        "strategy": "r11_tail_anomaly",
        "version": ROUTE_VERSION,
        "routes": ROUTES,
        "baseline_routes": BASELINE_ROUTES,
        "sessions": (("09:31", "11:30"), ("13:01", "14:56")),
        "tail_window": ("14:31", "14:56"),
        "expected_slots": 236,
        "minimum_complete_slots": 225,
        "minimum_valid_returns": 180,
        "history_days": HISTORY_DAYS,
        "minimum_history_days": 18,
        "candidate_rule": "descending, max 100, no fill",
        "merged_candidate_cap": 500,
        "future_labels_used_for_candidates": False,
    }
    run_id = (
        f"r11_tail_anomaly_{start:%Y%m%d}_{end:%Y%m%d}_"
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{fingerprint(config)[:8]}"
    )
    final_root = output_root.resolve() / run_id
    if final_root.exists():
        raise FileExistsError(final_root)
    building_root = final_root.with_name(f"{final_root.name}.building-{uuid.uuid4().hex[:8]}")
    recall_root = building_root / "recall"
    recall_root.mkdir(parents=True)
    histories: dict[str, deque[dict]] = {}
    last_seen: dict[str, int] = {}
    coverage_rows: list[dict] = []
    diagnostics: list[dict] = []
    input_records = list(reference_records)
    signal_set = set(signal_dates)
    started = time.monotonic()
    deadline = started + timeout_seconds
    try:
        first = max(0, date_index[signal_dates[0]] - HISTORY_DAYS)
        for position in range(first, date_index[signal_dates[-1]] + 1):
            if time.monotonic() >= deadline:
                raise TimeoutError("R-11 research exceeded timeout")
            day, path = dates[position], paths[position]
            scores = {route: {} for route in ROUTES}
            rejected = Counter()
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    digest.update(line)
                    records = _loads(line)
                    for symbol, record in records.items():
                        if len(symbol) != 6 or not symbol.isdigit():
                            continue
                        info = record.get("i") or {}
                        age = _stock_age(symbol, position, dates, listing_dates)
                        eligible, reason = _eligible_stock(
                            symbol, info, info.get("post_close", {}), age
                        )
                        if not eligible:
                            if day in signal_set:
                                rejected[reason] += 1
                            last_seen[symbol] = position
                            continue
                        previous = last_seen.get(symbol)
                        history = histories.setdefault(symbol, deque(maxlen=HISTORY_DAYS))
                        if previous is not None and position - previous > 1:
                            history.clear()
                        current = compute_current_features(
                            record.get("d") or [], signal_date=day.strftime("%Y%m%d")
                        )
                        if not current or not current.get("valid"):
                            if day in signal_set:
                                rejected[
                                    current.get("reject_reason", "invalid_current")
                                    if current
                                    else "invalid_current"
                                ] += 1
                            last_seen[symbol] = position
                            continue
                        if day in signal_set and len(history) >= HISTORY_DAYS:
                            values = compute_scores(list(history), current)
                            for route, value in values.items():
                                if math.isfinite(value):
                                    scores[route][symbol] = value
                            if math.isfinite(values["r11_tail_response"]):
                                diagnostics.append(
                                    {
                                        "signal_date": day.isoformat(),
                                        "symbol": symbol,
                                        "tail_response": values["r11_tail_response"],
                                        "tail_share": current["tail_share"],
                                        "tail_return": current["tail_return"],
                                        "tail_impact": current["tail_impact"],
                                        "tail_range": current["tail_range"],
                                        "close_position": current["close_position"],
                                        "complete_slot_count": current["complete_slot_count"],
                                        "valid_return_count": current["valid_return_count"],
                                    }
                                )
                        history.append(current)
                        last_seen[symbol] = position
            if day in signal_set:
                for route, route_scores in scores.items():
                    ranked = sorted(route_scores.items(), key=lambda row: (-row[1], row[0]))[:100]
                    _write_holdings(recall_root, day, route, ranked)
                coverage_rows.append(
                    {
                        "signal_date": day.isoformat(),
                        **{f"{route}_scored": len(scores[route]) for route in ROUTES},
                        "rejected_total": sum(rejected.values()),
                        "rejected_reasons": json.dumps(dict(rejected), ensure_ascii=False),
                    }
                )
            input_records.append(
                {"date": day.isoformat(), "path": str(path), "sha256": digest.hexdigest()}
            )
            if (position - first + 1) % 50 == 0 or position == date_index[signal_dates[-1]]:
                print(
                    f"R-11 feature scan: {position - first + 1}/"
                    f"{date_index[signal_dates[-1]] - first + 1} days, {day.isoformat()}, "
                    f"elapsed {time.monotonic() - started:.0f}s",
                    flush=True,
                )
        _copy_baseline(baseline_root, recall_root, signal_dates)
        write_csv(
            recall_root / "coverage.csv",
            ["signal_date", *[f"{r}_scored" for r in ROUTES], "rejected_total", "rejected_reasons"],
            coverage_rows,
        )
        write_csv(
            recall_root / "candidate_diagnostics.csv",
            list(diagnostics[0]) if diagnostics else ["signal_date"],
            diagnostics,
        )
        write_json(
            recall_root / "factor_catalog.json",
            [
                {"name": route, "version": ROUTE_VERSION, "status": "exploratory", "backtests": {}}
                for route in (*ROUTES, *BASELINE_ROUTES)
            ],
        )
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
        single = evaluate_outputs(
            final_root / "recall",
            dataset_root,
            recall_top_n=100,
            output_root=final_root / "evaluations" / "single_route_all",
        )
        incremental = evaluate_incremental_recall(
            final_root / "recall",
            dataset_root,
            output_root=final_root / "evaluations" / "incremental_v2",
            strategies=ROUTES,
            baseline_routes=BASELINE_ROUTES,
            top_k=100,
            budgets=(100, 200, 300, 500),
            block_length=20,
            bootstrap_iterations=2000,
            random_seed=20261220,
        )
        unified = compute_multi_route_report(
            final_root,
            final_root / "evaluations" / "recall_report.csv",
            cap=500,
            dataset_root=dataset_root,
            baseline_routes=BASELINE_ROUTES,
            added_routes=ROUTES,
            seed=20261220,
        )
        write_json(
            final_root / "run_summary.json",
            {
                "run_id": run_id,
                "status": "complete",
                "single_route_evaluation": str(single),
                "incremental_evaluation": str(incremental),
                "unified_report": str(unified),
                "baseline_routes": BASELINE_ROUTES,
                "labels_used_after_candidates_frozen": True,
                "elapsed_seconds": round(time.monotonic() - started, 2),
            },
        )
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
        "--output-root", type=Path, default=Path("output/recall_pipeline/tail_anomaly/runs")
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
