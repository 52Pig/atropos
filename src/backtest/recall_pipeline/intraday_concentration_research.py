"""Research R-20 minute-amount concentration against the shared v2 targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import shutil
import time
import uuid
from collections import Counter, defaultdict, deque
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import median

from recall.recall_intraday_concentration import (
    HISTORY_SESSIONS,
    compute_amount_concentration,
    concentration_shift_score,
)

from .incremental_evaluation import evaluate_incremental_recall
from .label_evaluation import (
    _evaluate_day,
    _read_csv,
    _summarize,
    evaluate_outputs,
)
from .sell_pressure_research import (
    _eligible_stock,
    _json_loads,
    _partition_date,
    _partitions,
    _reference_inputs,
    _stock_age,
    _write_holding,
)
from .storage import ArtifactManifest, fingerprint, read_git_provenance, write_csv, write_json

logger = logging.getLogger(__name__)

ROUTE = "intraday_amount_concentration_shift"
ROUTE_VERSION = "0.1.0"
BASELINE_ROUTE = "momentum_60_skip_1"
BASELINE_RUN_ID = "533d9028d4007fe665e7"
DEFAULT_BUDGETS = (100, 200, 300, 500)
MAX_CANDIDATES_PER_ROUTE = 100
MINUTE_AMOUNT_TOLERANCE = 0.02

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
    "eligible_universe_count",
    "valid_current_concentration_count",
    "valid_history_score_count",
    "candidate_count",
    "non_tail_peak_candidates",
    "insufficient_history_count",
]
DIAGNOSTIC_FIELDS = [
    "signal_date",
    "symbol",
    "rank",
    "score",
    "current_hhi",
    "prior_20_session_median_hhi",
    "hhi_ratio",
    "effective_minutes",
    "peak_minute",
    "peak_minute_share",
    "top_five_minute_share",
    "daily_amount_activity_ratio",
]
REJECTION_FIELDS = ["signal_date", "reason", "stock_days"]
COHORT_FIELDS = [
    "signal_date",
    "cohort",
    "label_status",
    "evaluation_universe_size",
    "recall_target_count",
    "rank_target_count",
    "candidate_count",
    "evaluable_candidate_count",
    "recall_target_hits",
    "precision_recall_target",
    "recall_recall_target",
    "lift_recall_target",
    "rank_target_hits",
    "rank_target_coverage",
    "candidate_return_5d_mean",
    "universe_return_5d_mean",
    "candidate_return_excess_5d_mean",
]
COHORT_SUMMARY_FIELDS = [
    "stage",
    "strategy",
    "version",
    "run_id",
    "top_n",
    "evaluated_days",
    "candidate_count_mean",
    "precision_recall_target_mean",
    "recall_recall_target_mean",
    "lift_recall_target_mean",
    "rank_target_hits_mean",
    "rank_target_coverage_mean",
    "candidate_return_5d_mean",
    "universe_return_5d_mean",
    "candidate_return_excess_5d_mean",
    "micro_precision_recall_target",
    "micro_recall_recall_target",
    "micro_lift_recall_target",
]
ACTIVITY_COHORTS = (
    ("activity_lt_0_5", 0.0, 0.5),
    ("activity_0_5_to_1", 0.5, 1.0),
    ("activity_1_to_2", 1.0, 2.0),
    ("activity_ge_2", 2.0, math.inf),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rank(scores: dict[str, float]) -> list[tuple[str, float]]:
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:MAX_CANDIDATES_PER_ROUTE]


def _read_baseline(
    baseline_recall_dir: Path, expected_dates: list[date]
) -> tuple[dict, list[dict[str, str]]]:
    manifest_path = baseline_recall_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "complete"
        or manifest.get("stage") != "stage1"
        or manifest.get("run_id") != BASELINE_RUN_ID
    ):
        raise ValueError(f"Expected the complete momentum baseline {BASELINE_RUN_ID}")

    catalog = json.loads((baseline_recall_dir / "factor_catalog.json").read_text(encoding="utf-8"))
    if BASELINE_ROUTE not in {factor.get("name") for factor in catalog}:
        raise ValueError(f"Baseline factor is absent: {BASELINE_ROUTE}")

    expected_outputs = manifest.get("outputs", {})
    baseline_root = baseline_recall_dir / "holdings" / BASELINE_ROUTE
    records = [
        {
            "path": str(manifest_path.resolve()),
            "size": manifest_path.stat().st_size,
            "sha256": _sha256(manifest_path),
        }
    ]
    for trade_day in expected_dates:
        source = baseline_root / f"{trade_day:%Y%m%d}.csv"
        relative = f"holdings/{BASELINE_ROUTE}/{source.name}"
        expected_hash = expected_outputs.get(relative)
        if not source.is_file() or expected_hash is None or _sha256(source) != expected_hash:
            raise ValueError(f"Missing or changed baseline holdings: {source}")
        records.append(
            {"path": str(source.resolve()), "size": source.stat().st_size, "sha256": expected_hash}
        )
    return manifest, records


def _copy_baseline_holdings(baseline_recall_dir: Path, recall_root: Path, trade_day: date) -> None:
    source = baseline_recall_dir / "holdings" / BASELINE_ROUTE / f"{trade_day:%Y%m%d}.csv"
    destination = recall_root / "holdings" / BASELINE_ROUTE / source.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def _history_baseline(history: deque[dict | None]) -> tuple[float, float] | None:
    if len(history) != HISTORY_SESSIONS or any(item is None for item in history):
        return None
    concentrations = [item["hhi"] for item in history]
    amounts = [item["total_amount"] for item in history]
    return median(concentrations), median(amounts)


def _cohort_evaluations(
    dataset_root: Path,
    daily_candidates: dict[str, list[dict]],
    run_id: str,
) -> tuple[list[dict], list[dict]]:
    """Evaluate fixed-score Top100 subgroups as diagnostics, not candidate routes."""
    dataset_manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    aliases = dataset_manifest.get("symbol_aliases")
    daily_rows = []
    current_month = None
    current_labels = {}
    for day, candidates in daily_candidates.items():
        month = day[:7].replace("-", "")
        if month != current_month:
            relative = f"labels/{month}.csv"
            label_path = dataset_root / relative
            expected_hash = dataset_manifest.get("outputs", {}).get(relative)
            if not expected_hash or _sha256(label_path) != expected_hash:
                raise ValueError(f"Missing or changed evaluation labels: {label_path}")
            current_labels = defaultdict(list)
            for row in _read_csv(label_path):
                current_labels[row["signal_date"]].append(row)
            current_month = month
        labels = current_labels.get(day, [])
        groups = {name: [] for name, _, _ in ACTIVITY_COHORTS}
        groups.update({"tail_peak": [], "non_tail_peak": []})
        for candidate in candidates:
            activity = candidate["daily_amount_activity_ratio"]
            cohort_name = next(
                name for name, lower, upper in ACTIVITY_COHORTS if lower <= activity < upper
            )
            groups[cohort_name].append(candidate)
            peak_group = "tail_peak" if candidate["peak_minute"] >= "1401" else "non_tail_peak"
            groups[peak_group].append(candidate)

        for cohort, members in groups.items():
            evaluated = _evaluate_day(
                "recall",
                cohort,
                day,
                labels,
                [{"symbol": row["symbol"]} for row in members],
                aliases,
            )
            daily_rows.append(
                {
                    key: evaluated[key]
                    for key in COHORT_FIELDS
                    if key not in {"cohort", "signal_date"}
                }
                | {"cohort": cohort, "signal_date": day}
            )

    summaries = []
    cohort_names = [name for name, _, _ in ACTIVITY_COHORTS] + ["tail_peak", "non_tail_peak"]
    for cohort in cohort_names:
        rows = [row for row in daily_rows if row["cohort"] == cohort]
        summary = _summarize(
            rows,
            stage="recall_diagnostic",
            name=cohort,
            version=ROUTE_VERSION,
            run_id=run_id,
            top_n=MAX_CANDIDATES_PER_ROUTE,
            backtest={},
        )
        summaries.append(summary)
    return daily_rows, summaries


def _write_cohort_evaluations(
    run_root: Path,
    dataset_root: Path,
    daily_candidates: dict[str, list[dict]],
    run_id: str,
) -> Path:
    cohort_daily, cohort_summary = _cohort_evaluations(dataset_root, daily_candidates, run_id)
    cohort_output = run_root / "evaluations" / "concentration_cohorts_v2"
    write_csv(cohort_output / "daily.csv", COHORT_FIELDS, cohort_daily)
    write_csv(cohort_output / "summary.csv", COHORT_SUMMARY_FIELDS, cohort_summary)
    write_json(
        cohort_output / "methodology.json",
        {
            "scope": "subgroups of the frozen R-20 score Top100, not independently selected routes",
            "activity_ratio": "current continuous-session amount divided by median previous-20-session continuous-session amount",
            "activity_buckets": [
                {"name": name, "lower_inclusive": lower, "upper_exclusive": upper}
                for name, lower, upper in ACTIVITY_COHORTS
            ],
            "peak_groups": {
                "tail_peak": "peak minute >= 14:01",
                "non_tail_peak": "peak minute < 14:01",
            },
            "labels_read_after_candidate_manifest_was_frozen": True,
            "dataset_version": "v2",
        },
    )
    return cohort_output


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
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
) -> Path:
    if end < start or timeout_seconds <= 0:
        raise ValueError("Date range and timeout must be positive and ordered")
    if not budgets or any(budget <= 0 or budget > 500 for budget in budgets):
        raise ValueError("Budgets must be within 1..500")

    input_root, references_root, dataset_root, baseline_recall_dir = map(
        Path.resolve, (input_root, references_root, dataset_root, baseline_recall_dir)
    )
    dataset_manifest_path = dataset_root / "manifest.json"
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    if dataset_manifest.get("dataset_version") != "v2":
        raise ValueError("R-20 requires the shared v2 evaluation dataset")

    all_paths = _partitions(input_root)
    all_dates = [_partition_date(path) for path in all_paths]
    date_indices = {trade_day: index for index, trade_day in enumerate(all_dates)}
    signal_dates = [trade_day for trade_day in all_dates if start <= trade_day <= end]
    if not signal_dates:
        raise FileNotFoundError("No PIT partitions overlap the requested dates")
    first_signal_index = date_indices[signal_dates[0]]
    warmup_index = max(0, first_signal_index - HISTORY_SESSIONS)
    input_dates = all_dates[warmup_index : date_indices[signal_dates[-1]] + 1]
    input_paths = all_paths[warmup_index : date_indices[signal_dates[-1]] + 1]

    baseline_manifest, baseline_records = _read_baseline(baseline_recall_dir, signal_dates)
    listing_dates, _, reference_records = _reference_inputs(references_root)
    config = {
        "input_root": str(input_root),
        "references_root": str(references_root),
        "dataset_root": str(dataset_root),
        "baseline_recall_dir": str(baseline_recall_dir),
        "baseline_run_id": baseline_manifest["run_id"],
        "baseline_factor": BASELINE_ROUTE,
        "route": ROUTE,
        "route_version": ROUTE_VERSION,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "warmup_start": input_dates[0].isoformat(),
        "continuous_sessions": (("09:31", "11:30"), ("13:01", "14:56")),
        "closing_auction_excluded_from": "14:57",
        "complete_minute_slots": 236,
        "history_sessions": HISTORY_SESSIONS,
        "score": "ln(current_hhi / median(previous_20_session_hhi))",
        "candidate_limit_per_route": MAX_CANDIDATES_PER_ROUTE,
        "merged_candidate_cap": 500,
        "budgets": budgets,
        "universe": "historically listed 20 sessions, non-ST, positive daily volume, excluding 000300",
        "minute_amount_unit": "ten-thousand CNY; concentration is dimensionless",
        "future_labels_used_for_candidates": False,
    }
    code_paths = {
        "research": Path(__file__).resolve(),
        "feature": Path(__file__).resolve().parents[2]
        / "recall"
        / "recall_intraday_concentration.py",
        "shared_universe_helpers": Path(__file__).resolve().with_name("sell_pressure_research.py"),
    }
    code_records = {name: _sha256(path) for name, path in code_paths.items()}
    run_id = (
        f"intraday_concentration_{start:%Y%m%d}_{end:%Y%m%d}_"
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{fingerprint([config, code_records])[:8]}"
    )
    final_root = output_root.resolve() / run_id
    if final_root.exists():
        raise FileExistsError(f"Research run already exists: {final_root}")
    building_root = final_root.with_name(f"{final_root.name}.building-{uuid.uuid4().hex[:8]}")
    recall_root = building_root / "recall"
    recall_root.mkdir(parents=True)

    history: dict[str, deque[dict | None]] = {}
    input_records = list(reference_records) + baseline_records
    daily_coverage = []
    daily_rejections = []
    candidate_diagnostics = []
    cohort_candidates = {}
    total_bytes = 0
    started = time.monotonic()
    deadline = started + timeout_seconds
    signal_date_set = set(signal_dates)

    try:
        for partition_number, (path, trade_day) in enumerate(
            zip(input_paths, input_dates), start=1
        ):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"R-20 research exceeded {timeout_seconds} seconds")

            partition_digest = hashlib.sha256()
            current_metrics: dict[str, dict | None] = {}
            eligible_count = 0
            valid_current_count = 0
            valid_score_count = 0
            insufficient_history_count = 0
            rejected = Counter()
            scores: dict[str, float] = {}
            diagnostics_by_symbol: dict[str, dict] = {}
            signal_date = trade_day.strftime("%Y%m%d")
            is_signal_day = trade_day in signal_date_set

            with path.open("rb") as stream:
                for line in stream:
                    partition_digest.update(line)
                    total_bytes += len(line)
                    if not line.strip():
                        continue
                    stock_records = _json_loads(line)
                    if not isinstance(stock_records, dict):
                        raise ValueError(f"Expected a stock object per JSONL line: {path}")

                    for symbol, record in stock_records.items():
                        if len(symbol) != 6 or not symbol.isdigit():
                            continue
                        if symbol in current_metrics:
                            raise ValueError(
                                f"Duplicate stock record in partition: {path} {symbol}"
                            )

                        info = record.get("i", {})
                        if info.get("trade_date") != signal_date:
                            raise ValueError(
                                f"PIT stock date differs from partition: {path} {symbol}"
                            )
                        if (
                            info.get("feature_frequency") != "daily"
                            or info.get("feature_cutoff") != "after_close"
                            or info.get("front_adjusted") is not False
                            or info.get("adjustment_basis_uses_future_actions") is not False
                        ):
                            raise ValueError(
                                f"Uncertified PIT timing or price basis: {path} {symbol}"
                            )

                        metrics, reason = compute_amount_concentration(
                            record.get("d") or [], signal_date=signal_date
                        )
                        post_close = info.get("post_close", {})
                        daily_amount = post_close.get("daily_amount")
                        if metrics is not None:
                            try:
                                reported_amount = float(daily_amount)
                            except (TypeError, ValueError):
                                reported_amount = math.nan
                            if not math.isfinite(reported_amount) or not math.isclose(
                                metrics["full_day_amount"],
                                reported_amount,
                                rel_tol=1e-6,
                                abs_tol=MINUTE_AMOUNT_TOLERANCE,
                            ):
                                metrics = None
                                reason = "minute_daily_amount_mismatch"

                        current_metrics[symbol] = metrics
                        if is_signal_day and reason:
                            rejected[reason] += 1

                        if not is_signal_day:
                            continue

                        age = _stock_age(symbol, date_indices[trade_day], all_dates, listing_dates)
                        eligible, exclusion = _eligible_stock(symbol, info, post_close, age)
                        if not eligible:
                            rejected[exclusion] += 1
                            continue
                        eligible_count += 1

                        if metrics is None:
                            continue
                        valid_current_count += 1
                        prior_history = history.get(symbol)
                        baseline = _history_baseline(prior_history or deque())
                        if baseline is None:
                            insufficient_history_count += 1
                            continue

                        prior_hhi, prior_amount = baseline
                        score = concentration_shift_score(
                            metrics["hhi"], [item["hhi"] for item in prior_history]
                        )
                        if score is None:
                            insufficient_history_count += 1
                            continue

                        amount_activity = metrics["total_amount"] / prior_amount
                        scores[symbol] = score
                        diagnostics_by_symbol[symbol] = {
                            "signal_date": trade_day.isoformat(),
                            "symbol": symbol,
                            "score": score,
                            "current_hhi": metrics["hhi"],
                            "prior_20_session_median_hhi": prior_hhi,
                            "hhi_ratio": metrics["hhi"] / prior_hhi,
                            "effective_minutes": metrics["effective_minutes"],
                            "peak_minute": metrics["peak_minute"],
                            "peak_minute_share": metrics["peak_minute_share"],
                            "top_five_minute_share": metrics["top_five_minute_share"],
                            "daily_amount_activity_ratio": amount_activity,
                        }

            ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[
                :MAX_CANDIDATES_PER_ROUTE
            ]
            valid_score_count = len(scores)

            if is_signal_day:
                _copy_baseline_holdings(baseline_recall_dir, recall_root, trade_day)
                _write_holding(
                    recall_root / "holdings" / ROUTE / f"{trade_day:%Y%m%d}.csv",
                    trade_day,
                    ROUTE,
                    ROUTE_VERSION,
                    ranked,
                )
                selected_symbols = {symbol for symbol, _ in ranked}
                daily_coverage.append(
                    {
                        "signal_date": trade_day.isoformat(),
                        "eligible_universe_count": eligible_count,
                        "valid_current_concentration_count": valid_current_count,
                        "valid_history_score_count": valid_score_count,
                        "candidate_count": len(ranked),
                        "non_tail_peak_candidates": sum(
                            diagnostics_by_symbol[symbol]["peak_minute"] < "1401"
                            for symbol in selected_symbols
                        ),
                        "insufficient_history_count": insufficient_history_count,
                    }
                )
                for rank, (symbol, _) in enumerate(ranked, start=1):
                    row = dict(diagnostics_by_symbol[symbol])
                    row["rank"] = rank
                    candidate_diagnostics.append(row)
                cohort_candidates[trade_day.isoformat()] = [
                    diagnostics_by_symbol[symbol] for symbol, _ in ranked
                ]
                for reason, count in rejected.items():
                    daily_rejections.append(
                        {
                            "signal_date": trade_day.isoformat(),
                            "reason": reason,
                            "stock_days": count,
                        }
                    )

            # Store T only after scoring T, so the history window ends at T-1.
            for symbol in history.keys() | current_metrics.keys():
                history.setdefault(symbol, deque(maxlen=HISTORY_SESSIONS)).append(
                    current_metrics.get(symbol)
                )

            input_records.append(
                {
                    "path": str(path.resolve()),
                    "size": path.stat().st_size,
                    "sha256": partition_digest.hexdigest(),
                }
            )
            if (
                partition_number == 1
                or partition_number % 25 == 0
                or partition_number == len(input_paths)
            ):
                message = (
                    f"processed {partition_number}/{len(input_paths)} partitions through {trade_day}, "
                    f"read_gib={total_bytes / (1024**3):.2f}, "
                    f"elapsed_seconds={time.monotonic() - started:.0f}"
                )
                logger.info(message)
                print(message, flush=True)

        write_csv(recall_root / "feature_coverage_daily.csv", COVERAGE_FIELDS, daily_coverage)
        write_csv(
            recall_root / "candidate_diagnostics.csv", DIAGNOSTIC_FIELDS, candidate_diagnostics
        )
        write_csv(recall_root / "data_quality_rejections.csv", REJECTION_FIELDS, daily_rejections)
        catalog = [
            {
                "name": name,
                "version": "exploratory_1",
                "status": "exploratory",
                "backtests": {},
            }
            for name in (BASELINE_ROUTE, ROUTE)
        ]
        write_json(recall_root / "factor_catalog.json", catalog)
        write_json(
            recall_root / "research_definition.json",
            {
                "schema_version": 1,
                "route": ROUTE,
                "route_version": ROUTE_VERSION,
                "formula_module": "recall.recall_intraday_concentration",
                "candidate_rule": "top 100 by score, descending; ties by six-digit symbol",
                "baseline_route": BASELINE_ROUTE,
                "future_labels_used_for_candidates": False,
                "feature_history_cutoff": "T-1",
                "candidate_exports": "holdings/<route>/<YYYYMMDD>.csv",
            },
        )

        repository_root = Path(__file__).resolve().parents[3]
        provenance = read_git_provenance(repository_root)
        manifest = ArtifactManifest(
            stage="stage1",
            run_id=run_id,
            stage_root=recall_root,
            config_fingerprint=fingerprint(config),
            data_fingerprint=fingerprint(input_records),
            code_fingerprint=fingerprint(
                {"modules": code_records, "version": "intraday_amount_concentration_v1"}
            ),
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

        single_route_evaluation = evaluate_outputs(
            final_root / "recall",
            dataset_root,
            recall_top_n=MAX_CANDIDATES_PER_ROUTE,
            output_root=final_root / "evaluations" / "single_route_v2",
        )
        cohort_output = _write_cohort_evaluations(
            final_root, dataset_root, cohort_candidates, run_id
        )
        incremental_evaluation = evaluate_incremental_recall(
            final_root / "recall",
            dataset_root,
            output_root=final_root / "evaluations" / "incremental_v2",
            strategies=(ROUTE,),
            baseline_routes=(BASELINE_ROUTE,),
            top_k=MAX_CANDIDATES_PER_ROUTE,
            budgets=budgets,
            block_length=20,
            bootstrap_iterations=2000,
            random_seed=20261217,
        )
        write_json(
            final_root / "run_summary.json",
            {
                "run_id": run_id,
                "status": "complete",
                "recall_root": str(final_root / "recall"),
                "single_route_evaluation": str(single_route_evaluation),
                "concentration_cohort_evaluation": str(cohort_output),
                "incremental_evaluation": str(incremental_evaluation),
                "input_bytes_read": total_bytes,
                "input_partitions": len(input_records)
                - len(reference_records)
                - len(baseline_records),
                "signal_days": len(daily_coverage),
                "elapsed_seconds": round(time.monotonic() - started, 2),
            },
        )
        return final_root
    except BaseException as exc:
        failure_root = building_root if building_root.exists() else final_root
        if failure_root.exists():
            write_json(
                failure_root / "FAILED.json",
                {
                    "status": "failed",
                    "run_id": run_id,
                    "processed_input_partitions": len(input_records),
                    "elapsed_seconds": round(time.monotonic() - started, 2),
                    "error": str(exc),
                },
            )
        raise


def evaluate_saved_run(
    run_root: Path,
    dataset_root: Path,
    *,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
) -> Path:
    """Finish evaluations from a complete, already-frozen stage1 R-20 run."""
    run_root = Path(run_root).resolve()
    dataset_root = Path(dataset_root).resolve()
    recall_root = run_root / "recall"
    manifest = json.loads((recall_root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("stage") != "stage1" or manifest.get("status") != "complete":
        raise ValueError("A complete frozen stage1 run is required for evaluation recovery")
    dataset_manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    if dataset_manifest.get("dataset_version") != "v2":
        raise ValueError("R-20 requires the shared v2 evaluation dataset")
    if not budgets or any(budget <= 0 or budget > 500 for budget in budgets):
        raise ValueError("Budgets must be within 1..500")

    diagnostics_path = recall_root / "candidate_diagnostics.csv"
    expected_hash = manifest.get("outputs", {}).get(diagnostics_path.name)
    if not expected_hash or _sha256(diagnostics_path) != expected_hash:
        raise ValueError(f"Missing or changed frozen candidate diagnostics: {diagnostics_path}")
    diagnostic_rows = _read_csv(diagnostics_path)
    daily_candidates = {}
    for row in diagnostic_rows:
        daily_candidates.setdefault(row["signal_date"], []).append(
            {
                "symbol": row["symbol"],
                "peak_minute": row["peak_minute"],
                "daily_amount_activity_ratio": float(row["daily_amount_activity_ratio"]),
            }
        )
    if not daily_candidates:
        raise ValueError("The frozen run has no candidate diagnostics to evaluate")

    single_root = run_root / "evaluations" / "single_route_v2"
    single_results = (
        [path for path in single_root.iterdir() if path.is_dir()] if single_root.is_dir() else []
    )
    if len(single_results) != 1 or not (single_results[0] / "report.html").is_file():
        single_route_evaluation = evaluate_outputs(
            recall_root,
            dataset_root,
            recall_top_n=MAX_CANDIDATES_PER_ROUTE,
            output_root=single_root,
        )
    else:
        single_route_evaluation = single_results[0]

    cohort_output = _write_cohort_evaluations(
        run_root, dataset_root, daily_candidates, manifest["run_id"]
    )
    incremental_evaluation = evaluate_incremental_recall(
        recall_root,
        dataset_root,
        output_root=run_root / "evaluations" / "incremental_v2",
        strategies=(ROUTE,),
        baseline_routes=(BASELINE_ROUTE,),
        top_k=MAX_CANDIDATES_PER_ROUTE,
        budgets=budgets,
        block_length=20,
        bootstrap_iterations=2000,
        random_seed=20261217,
    )
    summary = {
        "run_id": manifest["run_id"],
        "status": "complete",
        "recall_root": str(recall_root),
        "single_route_evaluation": str(single_route_evaluation),
        "concentration_cohort_evaluation": str(cohort_output),
        "incremental_evaluation": str(incremental_evaluation),
        "recovered_from_frozen_candidates": True,
    }
    prior_summary_path = run_root / "run_summary.json"
    if prior_summary_path.is_file():
        prior_summary = json.loads(prior_summary_path.read_text(encoding="utf-8"))
        prior_incremental = Path(prior_summary.get("incremental_evaluation", ""))
        if (
            prior_incremental.is_dir()
            and prior_incremental.resolve() != incremental_evaluation.resolve()
        ):
            write_json(
                prior_incremental / "SUPERSEDED.json",
                {
                    "status": "superseded",
                    "reason": "A selected-route evaluation included an empty baseline comparison.",
                    "replacement_evaluation": str(incremental_evaluation),
                },
            )
    write_json(run_root / "run_summary.json", summary)
    failure_marker = run_root / "FAILED.json"
    if failure_marker.is_file():
        previous_failure = json.loads(failure_marker.read_text(encoding="utf-8"))
        write_json(
            run_root / "RECOVERY.json",
            {
                "status": "recovered",
                "run_id": manifest["run_id"],
                "previous_evaluation_error": previous_failure.get("error"),
                "recovery_code_sha256": _sha256(Path(__file__).resolve()),
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
        previous_failure["status"] = "recovered"
        previous_failure["recovered_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(failure_marker, previous_failure)
    return run_root


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--baseline-recall-dir", type=Path)
    parser.add_argument("--evaluate-existing-run", type=Path)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("output/recall_pipeline/intraday_concentration/runs"),
    )
    parser.add_argument("--start", type=date.fromisoformat, default=date(2021, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025, 12, 31))
    parser.add_argument("--timeout-seconds", type=float, default=10800)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.evaluate_existing_run:
        result = evaluate_saved_run(
            args.evaluate_existing_run, args.dataset_root, budgets=tuple(args.budgets)
        )
        print(result)
        return 0
    if not args.input_root or not args.references or not args.baseline_recall_dir:
        parser.error(
            "--input-root, --references, and --baseline-recall-dir are required for a new scan"
        )
    result = run_research(
        args.input_root,
        args.references,
        args.dataset_root,
        args.baseline_recall_dir,
        args.output_root,
        args.start,
        args.end,
        timeout_seconds=args.timeout_seconds,
        budgets=tuple(args.budgets),
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
