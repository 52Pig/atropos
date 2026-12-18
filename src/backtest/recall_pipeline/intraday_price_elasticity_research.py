"""Run the frozen R-18 Pearson and OLS recall research routes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import time
import uuid
from collections import Counter, deque
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import median

import numpy as np

from .incremental_evaluation import evaluate_incremental_recall
from .intraday_price_elasticity_audit import (
    HISTORY_DAYS,
    MIN_HISTORY,
    MIN_OBSERVATIONS,
    VAR_FLOOR,
    _correlation,
    _fixed_window_return,
    _loads,
    _ols_slope,
    _parse_rows,
)
from .label_evaluation import evaluate_outputs
from .sell_pressure_research import (
    _eligible_stock,
    _partition_date,
    _partitions,
    _reference_inputs,
    _stock_age,
)
from .storage import ArtifactManifest, fingerprint, read_git_provenance, write_csv, write_json

ROUTE_PEARSON = "intraday_price_elasticity_pearson"
ROUTE_OLS = "intraday_price_elasticity_ols"
BASELINE_ROUTE = "momentum_60_skip_1"
ROUTES = (ROUTE_PEARSON, ROUTE_OLS)
ROUTE_VERSION = "0.1.0"
MAX_CANDIDATES = 100
DEFAULT_BUDGETS = (100, 200, 300, 500)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _holding(path: Path, trade_day: date, route: str, scores: list[tuple[str, float]]) -> None:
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
        for rank, (symbol, score) in enumerate(scores, 1):
            writer.writerow(
                {
                    "date": trade_day.isoformat(),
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
    source = source_root / "holdings" / BASELINE_ROUTE
    target = destination_root / "holdings" / BASELINE_ROUTE
    for trade_day in dates:
        source_file = source / f"{trade_day:%Y%m%d}.csv"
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
    input_root, references_root, dataset_root, baseline_root = map(
        lambda value: Path(value).resolve(),
        (input_root, references_root, dataset_root, baseline_root),
    )
    dataset_manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    if dataset_manifest.get("dataset_version") != "v2":
        raise ValueError("R-18 requires the shared v2 evaluation dataset")
    paths = _partitions(input_root)
    dates = [_partition_date(path) for path in paths]
    date_index = {trade_day: index for index, trade_day in enumerate(dates)}
    signal_dates = [trade_day for trade_day in dates if start <= trade_day <= end]
    if not signal_dates:
        raise FileNotFoundError("No PIT partitions overlap the requested date range")
    first = max(0, date_index[signal_dates[0]] - HISTORY_DAYS)
    last = date_index[signal_dates[-1]]
    listing_dates, _, reference_records = _reference_inputs(references_root)
    config = {
        "route_versions": {route: ROUTE_VERSION for route in ROUTES},
        "start": start.isoformat(),
        "end": end.isoformat(),
        "continuous_sessions": (("09:31", "11:30"), ("13:01", "14:56")),
        "closing_auction_excluded_from": "14:57",
        "slots": 236,
        "history_days": HISTORY_DAYS,
        "minimum_history_samples": MIN_HISTORY,
        "minimum_observations": MIN_OBSERVATIONS,
        "variance_floor": VAR_FLOOR,
        "candidate_rule": "positive score only, descending, max 100, no fill",
        "merged_candidate_cap": 500,
        "budgets": budgets,
        "future_labels_used_for_candidates": False,
    }
    run_id = (
        f"intraday_price_elasticity_{start:%Y%m%d}_{end:%Y%m%d}_"
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{fingerprint(config)[:8]}"
    )
    final_root = output_root.resolve() / run_id
    if final_root.exists():
        raise FileExistsError(final_root)
    building_root = final_root.with_name(f"{final_root.name}.building-{uuid.uuid4().hex[:8]}")
    recall_root = building_root / "recall"
    recall_root.mkdir(parents=True)
    signal_set = set(signal_dates)
    history: dict[str, deque[np.ndarray]] = {}
    last_seen: dict[str, int] = {}
    coverage: list[dict] = []
    diagnostics: list[dict] = []
    input_records = list(reference_records)
    started = time.monotonic()
    deadline = started + timeout_seconds
    try:
        for position in range(first, last + 1):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"R-18 research exceeded {timeout_seconds} seconds")
            trade_day = dates[position]
            path = paths[position]
            current: dict[str, dict] = {}
            scores = {route: {} for route in ROUTES}
            day_diagnostics: dict[str, dict] = {}
            rejected = Counter()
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
                        parsed = _parse_rows(record, trade_day)
                        current[symbol] = parsed
                        item = history.setdefault(symbol, deque(maxlen=HISTORY_DAYS))
                        prior = last_seen.get(symbol)
                        if prior is not None:
                            gap = position - prior - 1
                            if gap >= HISTORY_DAYS:
                                item.clear()
                            for _ in range(min(gap, HISTORY_DAYS)):
                                item.append(np.full(236, np.nan))
                        age = _stock_age(symbol, date_index[trade_day], dates, listing_dates)
                        eligible, reason = _eligible_stock(
                            symbol, parsed["info"], parsed["info"].get("post_close", {}), age
                        )
                        if trade_day in signal_set and not eligible:
                            rejected[reason] += 1
                        if (
                            trade_day in signal_set
                            and eligible
                            and not parsed["duplicate_any"]
                            and len(item) == HISTORY_DAYS
                        ):
                            history_array = np.stack(tuple(item))
                            positive = np.isfinite(history_array) & (history_array > 0)
                            medians = np.full(236, np.nan)
                            counts = positive.sum(axis=0)
                            for slot in range(236):
                                values = history_array[:, slot][positive[:, slot]]
                                if len(values) >= MIN_HISTORY:
                                    medians[slot] = float(median(values.tolist()))
                            use = parsed["valid"] & np.isfinite(medians) & (medians > 0)
                            slots = np.flatnonzero(use)
                            if len(slots) < MIN_OBSERVATIONS:
                                rejected["insufficient_valid_minutes"] += 1
                            else:
                                x = np.log(parsed["amounts"][slots] / medians[slots])
                                returns = parsed["returns"][slots]
                                variance = float(np.var(x))
                                sd = float(np.std(returns, ddof=1))
                                pearson = _correlation(x, returns)
                                ols = _ols_slope(x, returns)
                                if (
                                    pearson is None
                                    or ols is None
                                    or variance <= VAR_FLOOR
                                    or sd <= 0
                                ):
                                    rejected["invalid_score"] += 1
                                else:
                                    scores[ROUTE_PEARSON][symbol] = pearson
                                    scores[ROUTE_OLS][symbol] = ols
                                    day_diagnostics[symbol] = {
                                        "date": trade_day.isoformat(),
                                        "symbol": symbol,
                                        "pearson_score": pearson,
                                        "ols_score": ols,
                                        "n_observations": len(slots),
                                        "history_min": int(counts[slots].min()),
                                        "var_x": variance,
                                        "sd_r": sd,
                                        "intraday_return": _fixed_window_return(parsed),
                                    }
                        if parsed["duplicate_any"]:
                            item.clear()
                            item.extend([np.full(236, np.nan)])
                        else:
                            item.append(parsed["amounts"].copy())
                        last_seen[symbol] = position
            if trade_day in signal_set:
                day_counts = {route: len(values) for route, values in scores.items()}
                selected = {}
                for route in ROUTES:
                    ranked = sorted(
                        ((symbol, score) for symbol, score in scores[route].items() if score > 0),
                        key=lambda item: (-item[1], item[0]),
                    )[:MAX_CANDIDATES]
                    selected[route] = ranked
                    _holding(
                        recall_root / "holdings" / route / f"{trade_day:%Y%m%d}.csv",
                        trade_day,
                        route,
                        ranked,
                    )
                    for symbol, _ in ranked:
                        if symbol in day_diagnostics:
                            diagnostics.append(day_diagnostics[symbol])
                coverage.append(
                    {
                        "signal_date": trade_day.isoformat(),
                        "pearson_scored": day_counts[ROUTE_PEARSON],
                        "ols_scored": day_counts[ROUTE_OLS],
                        "pearson_candidates": len(selected[ROUTE_PEARSON]),
                        "ols_candidates": len(selected[ROUTE_OLS]),
                        "rejected_total": sum(rejected.values()),
                        "rejected_reasons": json.dumps(dict(rejected), ensure_ascii=False),
                    }
                )
            input_records.append(
                {"date": trade_day.isoformat(), "path": str(path), "sha256": digest.hexdigest()}
            )
        _copy_baseline(baseline_root, recall_root, signal_dates)
        write_csv(
            recall_root / "coverage.csv",
            [
                "signal_date",
                "pearson_scored",
                "ols_scored",
                "pearson_candidates",
                "ols_candidates",
                "rejected_total",
                "rejected_reasons",
            ],
            coverage,
        )
        write_csv(
            recall_root / "candidate_diagnostics.csv",
            [
                "date",
                "symbol",
                "pearson_score",
                "ols_score",
                "n_observations",
                "history_min",
                "var_x",
                "sd_r",
                "intraday_return",
            ],
            diagnostics,
        )
        factor_catalog = [
            {"name": route, "version": ROUTE_VERSION, "status": "exploratory", "backtests": {}}
            for route in (*ROUTES, BASELINE_ROUTE)
        ]
        write_json(recall_root / "factor_catalog.json", factor_catalog)
        write_json(recall_root / "research_definition.json", config | {"dataset_version": "v2"})
        repository_root = Path(__file__).resolve().parents[3]
        provenance = read_git_provenance(repository_root)
        manifest = ArtifactManifest(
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
        for artifact in sorted(recall_root.rglob("*")):
            if artifact.is_file() and artifact.name != "manifest.json":
                manifest.track(artifact)
        manifest.write()
        building_root.rename(final_root)
        evaluations = {}
        for route in ROUTES:
            evaluations[route] = str(
                evaluate_outputs(
                    final_root / "recall",
                    dataset_root,
                    recall_top_n=MAX_CANDIDATES,
                    output_root=final_root / "evaluations" / route,
                )
            )
        incremental = evaluate_incremental_recall(
            final_root / "recall",
            dataset_root,
            output_root=final_root / "evaluations" / "incremental_v2",
            strategies=ROUTES,
            baseline_routes=(BASELINE_ROUTE,),
            top_k=MAX_CANDIDATES,
            budgets=budgets,
            block_length=20,
            bootstrap_iterations=2000,
            random_seed=20261218,
        )
        summary = {
            "run_id": run_id,
            "status": "complete",
            "recall_root": str(final_root / "recall"),
            "single_route_evaluations": evaluations,
            "incremental_evaluation": str(incremental),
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
        default=Path("output/recall_pipeline/intraday_price_elasticity/runs"),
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
