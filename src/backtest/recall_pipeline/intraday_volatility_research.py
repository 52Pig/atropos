"""Build and evaluate independent intraday volatility recall features."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import time
import uuid
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

from recall.recall_intraday_volatility import compute_intraday_volatility_features

from .label_evaluation import evaluate_outputs
from .intraday_volatility_evaluation import evaluate_intraday_volatility_incremental
from .sell_pressure_research import (
    MINIMUM_CROSS_SECTION,
    _eligible_stock,
    _json_loads,
    _partition_date,
    _partitions,
    _reference_inputs,
    _stock_age,
    _top_candidates,
    _top_fixed_budget,
    _write_holding,
)
from .storage import ArtifactManifest, fingerprint, read_git_provenance, write_csv, write_json

logger = logging.getLogger(__name__)
FEATURE_ROUTES = (
    "intraday_upside_volatility",
    "intraday_downside_volatility",
    "intraday_total_volatility",
    "intraday_early_decline",
)
G0_CONTROL_ROUTE = "g0_early_decline_control"
ALL_ROUTES = (*FEATURE_ROUTES, G0_CONTROL_ROUTE)
BASELINE_ROUTE = "momentum_60_skip_1"
BASELINE_RUN_ID = "533d9028d4007fe665e7"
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
COVERAGE_FIELDS = [
    "signal_date",
    "route",
    "universe_count",
    "valid_score_count",
    "expected_candidates_at_20pct",
    "fills_100_slots",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_candidates(root: Path, day: date, scores: dict[str, dict[str, float]]) -> None:
    for route, route_scores in scores.items():
        _write_holding(
            root / "holdings" / route / f"{day:%Y%m%d}.csv",
            day,
            route,
            "0.1.0" if route != G0_CONTROL_ROUTE else "g0-control",
            _top_candidates(route_scores),
        )
        _write_holding(
            root
            / "candidate_experiments"
            / "fixed_top100"
            / "holdings"
            / route
            / f"{day:%Y%m%d}.csv",
            day,
            route,
            "0.1.0" if route != G0_CONTROL_ROUTE else "g0-control",
            _top_fixed_budget(route_scores),
        )


def run_research(
    input_root: Path,
    references_root: Path,
    dataset_root: Path,
    baseline_recall_dir: Path,
    output_root: Path,
    start: date,
    end: date,
    *,
    timeout_seconds: float = 10800,
) -> Path:
    if end < start or timeout_seconds <= 0:
        raise ValueError("Date range and timeout must be positive and ordered")
    if not (dataset_root / "manifest.json").is_file():
        raise FileNotFoundError(f"Missing fixed evaluation dataset: {dataset_root}")

    input_root, references_root, dataset_root, baseline_recall_dir = map(
        Path.resolve, (input_root, references_root, dataset_root, baseline_recall_dir)
    )
    dataset_manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    baseline_manifest = json.loads(
        (baseline_recall_dir / "manifest.json").read_text(encoding="utf-8")
    )
    if dataset_manifest.get("dataset_version") != "v2":
        raise ValueError("Intraday volatility research requires the shared v2 target dataset")
    if (
        baseline_manifest.get("run_id") != BASELINE_RUN_ID
        or baseline_manifest.get("stage") != "stage1"
        or baseline_manifest.get("status") != "complete"
    ):
        raise ValueError(f"Expected complete momentum baseline {BASELINE_RUN_ID}")
    all_paths = _partitions(input_root)
    all_dates = [_partition_date(path) for path in all_paths]
    date_indices = {day: index for index, day in enumerate(all_dates)}
    selected = [(path, day) for path, day in zip(all_paths, all_dates) if start <= day <= end]
    if not selected:
        raise FileNotFoundError("No PIT source partitions overlap the requested dates")

    listing_dates, _, reference_records = _reference_inputs(references_root)
    config = {
        "input_root": str(input_root),
        "references_root": str(references_root),
        "dataset_root": str(dataset_root),
        "baseline_recall_dir": str(baseline_recall_dir),
        "baseline_run_id": BASELINE_RUN_ID,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "features": list(FEATURE_ROUTES),
        "control_route": G0_CONTROL_ROUTE,
        "sessions": (("09:31", "11:30"), ("13:01", "14:56")),
        "closing_auction_excluded_from": "14:57",
        "minute_completeness": "all 236 continuous-session minute bars required",
        "candidate_rule": "top 20 percent capped at 100; separate fixed top 100 comparison exports",
        "universe": "listed 20 sessions, non-ST, positive daily volume, excluding 000300",
    }
    module_paths = {
        "research": Path(__file__).resolve(),
        "feature": Path(__file__).resolve().parents[2] / "recall" / "recall_intraday_volatility.py",
        "pit_universe_helpers": Path(__file__).resolve().with_name("sell_pressure_research.py"),
    }
    code_records = {key: _sha256(path) for key, path in module_paths.items()}
    run_id = (
        f"intraday_volatility_{start:%Y%m%d}_{end:%Y%m%d}_"
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{fingerprint([config, code_records])[:8]}"
    )
    final_root = output_root.resolve() / run_id
    if final_root.exists():
        raise FileExistsError(f"Research run already exists: {final_root}")
    building_root = final_root.with_name(f"{final_root.name}.building-{uuid.uuid4().hex[:8]}")
    recall_root = building_root / "recall"
    recall_root.mkdir(parents=True)
    started = time.monotonic()
    deadline = started + timeout_seconds
    input_records = []
    daily_coverage = []
    daily_quality = []
    total_bytes = 0

    try:
        for partition_number, (path, trade_day) in enumerate(selected, start=1):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"PIT volatility research exceeded {timeout_seconds} seconds")
            digest = hashlib.sha256()
            today_symbols = set()
            eligible_count = 0
            scores: dict[str, dict[str, float]] = {route: {} for route in ALL_ROUTES}
            day_rejections: Counter = Counter()

            with path.open("rb") as stream:
                for line in stream:
                    digest.update(line)
                    total_bytes += len(line)
                    if not line.strip():
                        continue
                    stocks = _json_loads(line)
                    if not isinstance(stocks, dict):
                        raise ValueError(f"Expected an object per PIT JSONL line: {path}")
                    for symbol, record in stocks.items():
                        if len(symbol) != 6 or not symbol.isdigit():
                            continue
                        today_symbols.add(symbol)
                        info = record.get("i", {})
                        if info.get("trade_date") != trade_day.strftime("%Y%m%d"):
                            raise ValueError(
                                f"PIT stock date differs from partition: {path} {symbol}"
                            )
                        if (
                            info.get("feature_frequency") != "daily"
                            or info.get("feature_cutoff") != "after_close"
                        ):
                            raise ValueError(f"Unexpected PIT feature timing: {path} {symbol}")
                        if (
                            info.get("front_adjusted") is not False
                            or info.get("adjustment_basis_uses_future_actions") is not False
                        ):
                            raise ValueError(f"Uncertified adjustment basis: {path} {symbol}")

                        age = _stock_age(symbol, date_indices[trade_day], all_dates, listing_dates)
                        eligible, reason = _eligible_stock(
                            symbol, info, info.get("post_close", {}), age
                        )
                        if not eligible:
                            day_rejections[reason] += 1
                            continue
                        eligible_count += 1

                        features = compute_intraday_volatility_features(
                            record.get("d") or [], signal_date=trade_day.strftime("%Y%m%d")
                        )
                        if features is None:
                            day_rejections["continuous_session_minutes_incomplete_or_invalid"] += 1
                            continue
                        for route in FEATURE_ROUTES:
                            value = float(features[route])
                            if math.isfinite(value):
                                scores[route][symbol] = value
                        if features["early_return"] <= -0.005:
                            scores[G0_CONTROL_ROUTE][symbol] = float(
                                features["intraday_early_decline"]
                            )

            for route, route_scores in scores.items():
                score_count = len(route_scores)
                standard_count = (
                    min(score_count, math.floor(score_count * 0.2), 100)
                    if score_count >= MINIMUM_CROSS_SECTION
                    else 0
                )
                daily_coverage.append(
                    {
                        "signal_date": trade_day.isoformat(),
                        "route": route,
                        "universe_count": eligible_count,
                        "valid_score_count": score_count,
                        "expected_candidates_at_20pct": standard_count,
                        "fills_100_slots": int(score_count >= 500),
                    }
                )
            for reason, count in day_rejections.items():
                daily_quality.append(
                    {"signal_date": trade_day.isoformat(), "reason": reason, "stock_days": count}
                )

            _write_candidates(recall_root, trade_day, scores)
            input_records.append(
                {
                    "path": str(path),
                    "size": path.stat().st_size,
                    "sha256": digest.hexdigest(),
                }
            )
            if (
                partition_number == 1
                or partition_number % 25 == 0
                or partition_number == len(selected)
            ):
                elapsed = time.monotonic() - started
                message = (
                    f"processed {partition_number}/{len(selected)} partitions through {trade_day}, "
                    f"read_gib={total_bytes / (1024**3):.2f}, elapsed_seconds={elapsed:.0f}"
                )
                logger.info(message)
                print(message, flush=True)

        write_csv(recall_root / "feature_coverage_daily.csv", COVERAGE_FIELDS, daily_coverage)
        quality_fields = ["signal_date", "reason", "stock_days"]
        write_csv(recall_root / "data_quality_rejections.csv", quality_fields, daily_quality)
        catalog = [
            {
                "name": route,
                "version": "0.1.0" if route != G0_CONTROL_ROUTE else "g0-control",
                "status": "exploratory",
                "backtests": {},
            }
            for route in ALL_ROUTES
        ]
        write_json(recall_root / "factor_catalog.json", catalog)
        write_json(
            recall_root / "research_definition.json",
            {
                "schema_version": 1,
                "features": list(FEATURE_ROUTES),
                "control_route": G0_CONTROL_ROUTE,
                "formula_module": "recall.recall_intraday_volatility",
                "future_labels_used_for_candidates": False,
                "candidate_exports": {
                    "standard": "holdings/<route>/<YYYYMMDD>.csv",
                    "fixed_top100": "candidate_experiments/fixed_top100/holdings/<route>/<YYYYMMDD>.csv",
                },
            },
        )

        provenance = read_git_provenance(Path(__file__).resolve().parents[3])
        manifest = ArtifactManifest(
            stage="stage1",
            run_id=run_id,
            stage_root=recall_root,
            config_fingerprint=fingerprint(config),
            data_fingerprint=fingerprint(input_records + reference_records),
            code_fingerprint=fingerprint(
                {"modules": code_records, "version": "intraday_volatility_research_v1"}
            ),
            configuration=config,
            input_files=input_records + reference_records,
            git_commit=provenance.get("git_commit"),
            git_worktree_dirty=provenance.get("git_worktree_dirty"),
        )
        for artifact in sorted(recall_root.rglob("*")):
            if artifact.is_file() and artifact.name != "manifest.json":
                manifest.track(artifact)
        manifest.write()
        building_root.rename(final_root)
        label_evaluation = evaluate_outputs(
            final_root / "recall",
            dataset_root,
            recall_top_n=100,
            output_root=final_root / "evaluations" / "single_route_v2",
        )
        fixed_budget_evaluation = evaluate_intraday_volatility_incremental(
            final_root,
            baseline_recall_dir,
            dataset_root,
        )
        write_json(
            final_root / "run_summary.json",
            {
                "run_id": run_id,
                "recall_root": str(final_root / "recall"),
                "single_route_evaluation": str(label_evaluation),
                "fixed_budget_evaluation": str(fixed_budget_evaluation),
                "input_bytes_read": total_bytes,
                "input_partitions": len(input_records),
                "elapsed_seconds": round(time.monotonic() - started, 2),
            },
        )
        return final_root
    except BaseException:
        if building_root.exists():
            write_json(
                building_root / "FAILED.json",
                {
                    "status": "failed",
                    "last_completed_partitions": len(input_records),
                    "run_id": run_id,
                },
            )
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--baseline-recall-dir", type=Path, required=True)
    parser.add_argument(
        "--output-root", type=Path, default=Path("output/recall_pipeline/intraday_volatility/runs")
    )
    parser.add_argument("--start", type=date.fromisoformat, default=date(2021, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025, 12, 31))
    parser.add_argument("--timeout-seconds", type=float, default=10800)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = run_research(
        args.input_root,
        args.references,
        args.dataset_root,
        args.baseline_recall_dir,
        args.output_root,
        args.start,
        args.end,
        timeout_seconds=args.timeout_seconds,
    )
    print(f"Research complete: {result}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
