"""Build and evaluate the R-19 volatility-expansion recall routes."""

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

import numpy as np

from recall.recall_volatility_expansion import (
    HISTORY_DAYS,
    compute_current_features,
    compute_expansion_scores,
)

from .incremental_evaluation import evaluate_incremental_recall
from .intraday_price_elasticity_audit import _loads, _partitions
from .label_evaluation import evaluate_outputs
from .multi_route_metrics import compute as compute_multi_route_report
from .sell_pressure_research import (
    _eligible_stock,
    _reference_inputs,
    _stock_age,
)
from .storage import ArtifactManifest, fingerprint, read_git_provenance, write_csv, write_json

ROUTES = (
    "r19_expansion_rank",
    "r19_expansion_yesterday",
    "r19_expansion_yesterday_090",
    "r19_expansion_yesterday_075",
    "r19_expansion_raw",
    "r19_total_volatility_control",
)
BASELINE_ROUTES = ("momentum_60_skip_1", "intraday_price_elasticity_ols", "r10_trend_band")
ROUTE_VERSION = "0.3.0"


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
        raise ValueError("date range and timeout must be positive and ordered")
    input_root, references_root, dataset_root, baseline_root = map(
        Path.resolve, (input_root, references_root, dataset_root, baseline_root)
    )
    manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("dataset_version") != "v2":
        raise ValueError("R-19 requires the shared v2 evaluation dataset")
    paths, dates = _partitions(input_root)
    date_index = {day: index for index, day in enumerate(dates)}
    signal_dates = [day for day in dates if start <= day <= end]
    if not signal_dates:
        raise FileNotFoundError("No PIT partitions overlap the requested date range")
    listing_dates, _, reference_records = _reference_inputs(references_root)
    config = {
        "strategy": "r19_volatility_expansion",
        "version": ROUTE_VERSION,
        "routes": ROUTES,
        "baseline_routes": BASELINE_ROUTES,
        "sessions": (("09:31", "11:30"), ("13:01", "14:56")),
        "minimum_complete_slots": 225,
        "minimum_valid_returns": 150,
        "history_days": HISTORY_DAYS,
        "minimum_history_days": 18,
        "recent_low_state_days": 5,
        "yesterday_low_state_multipliers": {
            "r19_expansion_yesterday": 1.0,
            "r19_expansion_yesterday_090": 0.9,
            "r19_expansion_yesterday_075": 0.75,
        },
        "small_denominator_threshold": 1e-4,
        "matching_rv_bins": 10,
        "matching_liquidity_bins": 5,
        "candidate_rule": "descending, max 100, no fill",
        "merged_candidate_cap": 500,
        "future_labels_used_for_candidates": False,
    }
    run_id = (
        f"r19_volatility_expansion_{start:%Y%m%d}_{end:%Y%m%d}_"
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{fingerprint(config)[:8]}"
    )
    final_root = output_root.resolve() / run_id
    if final_root.exists():
        raise FileExistsError(final_root)
    building_root = final_root.with_name(f"{final_root.name}.building-{uuid.uuid4().hex[:8]}")
    recall_root = building_root / "recall"
    recall_root.mkdir(parents=True)
    history: dict[str, deque[dict]] = {}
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
                raise TimeoutError(f"R-19 research exceeded {timeout_seconds} seconds")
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
                        item = history.setdefault(symbol, deque(maxlen=HISTORY_DAYS))
                        if previous is not None and position - previous > 1:
                            item.clear()
                        current = compute_current_features(
                            record.get("d") or [], signal_date=day.strftime("%Y%m%d")
                        )
                        if current is None or not current.get("valid"):
                            if day in signal_set:
                                rejected[
                                    current.get("reject_reason", "invalid_current")
                                    if current
                                    else "invalid_current"
                                ] += 1
                            last_seen[symbol] = position
                            continue
                        if day in signal_set and len(item) >= HISTORY_DAYS:
                            values = compute_expansion_scores(list(item), current)
                            for route, value in values.items():
                                if math.isfinite(value):
                                    scores[route][symbol] = value
                            if math.isfinite(values["r19_expansion_rank"]):
                                denominator = float(
                                    np.median([x["rv"] for x in item if x.get("rv", 0) > 0])
                                )
                                diagnostics.append(
                                    {
                                        "signal_date": day.isoformat(),
                                        "symbol": symbol,
                                        "rv_current": current["rv"],
                                        "rv_up": current["rv_up"],
                                        "rv_down": current["rv_down"],
                                        "history_median_rv": denominator,
                                        "expansion_score": values["r19_expansion_rank"],
                                        "complete_slot_count": current["complete_slot_count"],
                                        "valid_return_count": current["valid_return_count"],
                                        "small_history_denominator": denominator < 1e-4,
                                        "amount": current["amount"],
                                    }
                                )
                        item.append(current)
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
                    f"R-19 feature scan: {position - first + 1}/"
                    f"{date_index[signal_dates[-1]] - first + 1} trading days, "
                    f"signal day {day.isoformat()}, elapsed "
                    f"{time.monotonic() - started:.0f}s",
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
        single_route_evaluation = evaluate_outputs(
            final_root / "recall",
            dataset_root,
            recall_top_n=100,
            output_root=final_root / "evaluations" / "single_route_all",
        )
        print(
            "R-19 single-route evaluations complete; starting incremental evaluations.", flush=True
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
        unified_report = str(
            compute_multi_route_report(
                final_root,
                final_root / "evaluations" / "recall_report.csv",
                cap=500,
                dataset_root=dataset_root,
                baseline_routes=BASELINE_ROUTES,
                added_routes=ROUTES,
                seed=20261220,
            )
        )
        print("R-19 unified report complete.", flush=True)
        write_json(
            final_root / "run_summary.json",
            {
                "run_id": run_id,
                "status": "complete",
                "single_route_evaluation": str(single_route_evaluation),
                "incremental_evaluation": str(incremental),
                "unified_report": unified_report,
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


def evaluate_frozen_run(run_root: Path, dataset_root: Path) -> Path:
    """Evaluate already frozen candidates without rescanning PIT minute partitions."""
    run_root, dataset_root = Path(run_root).resolve(), Path(dataset_root).resolve()
    recall_root = run_root / "recall"
    run_manifest = json.loads((recall_root / "manifest.json").read_text(encoding="utf-8"))
    if run_manifest.get("stage") != "stage1" or run_manifest.get("status") != "complete":
        raise ValueError("A complete frozen R-19 Stage 1 run is required")
    catalog = json.loads((recall_root / "factor_catalog.json").read_text(encoding="utf-8"))
    routes = tuple(item["name"] for item in catalog)
    single_candidates = sorted(
        (run_root / "evaluations" / "r19_expansion_rank").glob("*/manifest.json")
    )
    single_route_evaluation = None
    for manifest_path in single_candidates:
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            saved.get("recall_run_id") == run_manifest.get("run_id")
            and (manifest_path.parent / "summary.csv").is_file()
            and (manifest_path.parent / "daily_metrics.csv").is_file()
        ):
            single_route_evaluation = manifest_path.parent
            break
    if single_route_evaluation is None:
        single_route_evaluation = evaluate_outputs(
            recall_root,
            dataset_root,
            recall_top_n=100,
            output_root=run_root / "evaluations" / "single_route_all",
        )
    print(f"Single-route evaluation ready: {single_route_evaluation}", flush=True)
    incremental = evaluate_incremental_recall(
        recall_root,
        dataset_root,
        output_root=run_root / "evaluations" / "incremental_v2",
        strategies=tuple(route for route in routes if route not in BASELINE_ROUTES),
        baseline_routes=BASELINE_ROUTES,
        top_k=100,
        budgets=(100, 200, 300, 500),
        block_length=20,
        bootstrap_iterations=2000,
        random_seed=20261220,
    )
    print(f"Incremental evaluation complete: {incremental}", flush=True)
    unified_report = compute_multi_route_report(
        run_root,
        run_root / "evaluations" / "recall_report.csv",
        cap=500,
        dataset_root=dataset_root,
        baseline_routes=BASELINE_ROUTES,
        added_routes=tuple(route for route in routes if route not in BASELINE_ROUTES),
        seed=20261220,
    )
    write_json(
        run_root / "run_summary.json",
        {
            "run_id": run_manifest["run_id"],
            "status": "complete",
            "single_route_evaluation": str(single_route_evaluation),
            "incremental_evaluation": str(incremental),
            "unified_report": str(unified_report),
            "baseline_routes": BASELINE_ROUTES,
            "labels_used_after_candidates_frozen": True,
        },
    )
    return unified_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--references-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument(
        "--output-root", type=Path, default=Path("output/recall_pipeline/volatility_expansion/runs")
    )
    parser.add_argument("--start", type=date.fromisoformat, default=date(2021, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025, 12, 31))
    parser.add_argument("--timeout-seconds", type=float, default=10800)
    parser.add_argument("--evaluate-existing", type=Path)
    args = parser.parse_args()
    if args.evaluate_existing:
        print(evaluate_frozen_run(args.evaluate_existing, args.dataset_root))
        return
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
