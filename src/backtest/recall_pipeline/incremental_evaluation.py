"""Evaluate recall-route contributions and fixed-budget portfolio coverage."""

from __future__ import annotations

import argparse
import csv
from datetime import date
import hashlib
import html
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Iterable

import numpy as np

from recall.combine import DEFAULT_MERGED_CAP, round_robin_candidates

from .storage import evaluation_output_root, sha256_file, write_csv, write_json


DEFAULT_STRATEGIES = ("momentum_60_skip_1", "reversal_5", "reversal_20")
DEFAULT_BUDGETS = (100, 200, 300, 500, DEFAULT_MERGED_CAP)
DEFAULT_BLOCK_LENGTH = 20
DEFAULT_BOOTSTRAP_ITERATIONS = 2000
DEFAULT_RANDOM_SEED = 20261216
DEFAULT_ROLLING_WINDOW = 252

NATURAL_FIELDS = [
    "comparison",
    "scope",
    "signal_date",
    "valid_targets",
    "baseline_routes",
    "added_routes",
    "baseline_evaluable",
    "augmented_evaluable",
    "baseline_precision",
    "augmented_precision",
    "baseline_candidate_count",
    "baseline_hits",
    "baseline_recall",
    "augmented_candidate_count",
    "augmented_hits",
    "augmented_recall",
    "unique_candidates_added",
    "unique_target_hits_added",
    "incremental_recall",
    "unique_evaluable",
    "random_sample_count",
    "random_pool_count",
    "random_pool_target_count",
    "random_expected_hits",
    "random_expected_recall_increment",
    "random_excess_hits",
    "random_excess_recall",
    "unique_precision",
    "unique_lift",
    "repeated_hits",
]
FIXED_FIELDS = [
    "comparison",
    "scope",
    "budget",
    "signal_date",
    "valid_targets",
    "baseline_routes",
    "added_routes",
    "baseline_evaluable",
    "augmented_evaluable",
    "baseline_precision",
    "augmented_precision",
    "baseline_candidate_count",
    "baseline_hits",
    "baseline_recall",
    "augmented_candidate_count",
    "augmented_hits",
    "augmented_recall",
    "new_hits",
    "displaced_hits",
    "truncated_count",
    "crossed_cap",
    "net_target_hits",
    "delta_recall",
    "baseline_fill_rate",
    "augmented_fill_rate",
]
YEAR_FIELDS = [
    "comparison",
    "scope",
    "budget",
    "year",
    "valid_days",
    "all_paired_days",
    "baseline_recall_mean",
    "augmented_recall_mean",
    "delta_recall_mean",
    "all_paired_delta_recall_mean",
    "positive_delta_day_fraction",
    "mean_net_target_hits",
    "mean_random_sample_count",
    "mean_random_expected_hits",
    "mean_random_hit_advantage",
    "mean_random_expected_recall_increment",
    "mean_random_recall_advantage",
    "random_hit_advantage_positive_day_fraction",
    "random_recall_advantage_positive_day_fraction",
]
ROLLING_FIELDS = [
    "comparison",
    "scope",
    "budget",
    "window_length_days",
    "window_start",
    "window_end",
    "valid_days",
    "mean_delta_recall",
    "positive_delta_day_fraction",
    "mean_random_recall_advantage",
    "fully_filled_days",
]
EVENT_CLUSTER_FIELDS = [
    "comparison",
    "scope",
    "cluster_id",
    "cluster_start",
    "cluster_end",
    "cluster_signal_days",
    "cluster_unique_target_hits",
    "full_mean_incremental_recall",
    "leave_cluster_out_mean_incremental_recall",
    "incremental_recall_change",
    "leave_cluster_out_random_recall_advantage",
]


def block_bootstrap_mean_interval(
    values: list[float],
    *,
    block_length: int = DEFAULT_BLOCK_LENGTH,
    iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    seed: int = DEFAULT_RANDOM_SEED,
) -> dict:
    """Return a moving-block percentile interval for the mean daily difference."""
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    if not len(finite):
        return {"observations": 0, "mean": None, "lower_95": None, "upper_95": None}
    if block_length <= 0 or iterations <= 0:
        raise ValueError("block_length and iterations must be positive")
    if len(finite) < block_length:
        return {
            "observations": int(len(finite)),
            "mean": float(finite.mean()),
            "lower_95": None,
            "upper_95": None,
        }

    blocks_per_sample = math.ceil(len(finite) / block_length)
    starts = np.random.default_rng(seed).integers(
        0, len(finite) - block_length + 1, size=(iterations, blocks_per_sample)
    )
    offsets = np.arange(block_length, dtype=np.int64)
    indices = (starts[:, :, None] + offsets).reshape(iterations, -1)[:, : len(finite)]
    bootstrap_means = finite[indices].mean(axis=1)
    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
    return {
        "observations": int(len(finite)),
        "mean": float(finite.mean()),
        "lower_95": float(lower),
        "upper_95": float(upper),
    }


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest_file_hash(manifest: dict, relative: str, root: Path) -> str:
    expected = manifest.get("outputs", {}).get(relative)
    if not expected:
        raise ValueError(f"Artifact is not registered in its manifest: {relative}")
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"Manifest artifact escapes its root: {relative}") from exc
    if not path.is_file():
        raise FileNotFoundError(f"Manifest artifact is missing: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"Artifact checksum mismatch: {path}")
    return actual


def _load_daily_targets(
    dataset_root: Path,
    dataset_manifest: dict,
    candidate_dates: set[str],
    *,
    valid_symbols: dict[str, set[str]] | None = None,
) -> tuple[dict, dict, dict, dict]:
    daily_summary_path = dataset_root / "daily_summary.csv"
    summary_hash = _manifest_file_hash(dataset_manifest, "daily_summary.csv", dataset_root)
    valid_days = {}
    target_counts = {}
    with daily_summary_path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            day = row["signal_date"]
            valid_days[day] = int(row["valid_labels"])
            target_counts[day] = int(row["recall_target_count"])

    relevant_days = {
        f"{day[:4]}-{day[4:6]}-{day[6:8]}"
        for day in candidate_dates
        if f"{day[:4]}-{day[4:6]}-{day[6:8]}" in valid_days
    }
    valid_days = {day: count for day, count in valid_days.items() if day in relevant_days}
    target_counts = {day: count for day, count in target_counts.items() if day in relevant_days}
    relevant_months = sorted({day[:7].replace("-", "") for day in relevant_days})
    targets_by_day: dict[str, set[str]] = {}
    label_hashes = {}
    for month in relevant_months:
        relative = f"labels/{month}.csv"
        label_hashes[relative] = _manifest_file_hash(dataset_manifest, relative, dataset_root)
        path = dataset_root / relative
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                day = row["signal_date"]
                if day not in valid_days or row["label_status"] != "valid":
                    continue
                if valid_symbols is not None:
                    valid_symbols.setdefault(day, set()).add(
                        row.get("security_id") or row["symbol"]
                    )
                if row["recall_target"].lower() == "true":
                    targets_by_day.setdefault(day, set()).add(
                        row.get("security_id") or row["symbol"]
                    )

    for day, expected in target_counts.items():
        observed = len(targets_by_day.get(day, set()))
        if observed != expected:
            raise ValueError(
                f"Label target count mismatch on {day}: manifest summary={expected}, rows={observed}"
            )
    return (
        targets_by_day,
        valid_days,
        target_counts,
        {
            "daily_summary.csv": summary_hash,
            **label_hashes,
        },
    )


def _comparison_specs(
    strategies: tuple[str, ...],
    all_routes: tuple[str, ...],
    budgets: tuple[int, ...],
    baseline_routes: tuple[str, ...] | None = None,
) -> list[dict]:
    if baseline_routes is not None:
        baseline = tuple(sorted(set(baseline_routes)))
        if not baseline or set(baseline) & set(strategies):
            raise ValueError(
                "Explicit baseline routes must be non-empty and separate from strategies"
            )
        unknown = sorted(set(baseline) - set(all_routes))
        if unknown:
            raise ValueError(f"Explicit baseline routes are absent from this run: {unknown}")
        comparisons = []
        for strategy in strategies:
            master = tuple(sorted((*baseline, strategy)))
            comparisons.append(
                {
                    "comparison": f"{strategy}_vs_baseline_{'_'.join(baseline)}",
                    "scope": "baseline_routes",
                    "baseline_routes": baseline,
                    "added_routes": (strategy,),
                    "budgets": budgets,
                    "master_routes": master,
                }
            )
        if len(strategies) > 1:
            comparisons.append(
                {
                    "comparison": f"selected_{len(strategies)}_vs_baseline_{'_'.join(baseline)}",
                    "scope": "baseline_routes",
                    "baseline_routes": baseline,
                    "added_routes": tuple(strategies),
                    "budgets": budgets,
                    "master_routes": tuple(sorted((*baseline, *strategies))),
                }
            )
        return comparisons

    selected = set(strategies)
    other_routes = tuple(route for route in all_routes if route not in selected)
    comparisons = []
    for strategy in strategies:
        comparisons.append(
            {
                "comparison": f"{strategy}_vs_other_10",
                "scope": "all_routes",
                "baseline_routes": tuple(route for route in all_routes if route != strategy),
                "added_routes": (strategy,),
                "budgets": budgets,
                "master_routes": all_routes,
            }
        )
        selected_baseline = tuple(route for route in strategies if route != strategy)
        if len(strategies) > 1 and selected_baseline:
            comparisons.append(
                {
                    "comparison": f"{strategy}_vs_other_selected",
                    "scope": "selected_routes",
                    "baseline_routes": selected_baseline,
                    "added_routes": (strategy,),
                    "budgets": budgets,
                    "master_routes": tuple(sorted(strategies)),
                }
            )
    if len(strategies) > 1 and other_routes:
        comparisons.append(
            {
                "comparison": f"selected_{len(strategies)}_vs_other_routes",
                "scope": "all_routes",
                "baseline_routes": other_routes,
                "added_routes": tuple(strategies),
                "budgets": budgets,
                "master_routes": all_routes,
            }
        )
    return comparisons


def _load_candidates(
    recall_dir: Path, recall_manifest: dict, route_names: list[str], top_k: int
) -> tuple[dict[str, dict[str, list[str]]], str]:
    candidates_by_day: dict[str, dict[str, list[str]]] = {}
    digest = hashlib.sha256()
    for route in route_names:
        route_root = recall_dir / "holdings" / route
        paths = sorted(route_root.glob("*.csv"))
        if not paths:
            raise FileNotFoundError(f"No holdings were found for route {route}: {route_root}")
        for path in paths:
            day_key = path.stem
            relative = f"holdings/{route}/{path.name}"
            file_hash = _manifest_file_hash(recall_manifest, relative, recall_dir)
            digest.update(relative.encode("utf-8"))
            digest.update(file_hash.encode("ascii"))
            rows = []
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    if row.get("side") != "long" or int(row.get("rank", 0)) > top_k:
                        continue
                    rows.append((int(row["rank"]), row["symbol"]))
            rows.sort(key=lambda item: (item[0], item[1]))
            symbols = []
            seen = set()
            for _, symbol in rows:
                if symbol not in seen:
                    seen.add(symbol)
                    symbols.append(symbol)
            candidates_by_day.setdefault(day_key, {})[route] = symbols
    return candidates_by_day, digest.hexdigest()


def _route_candidate_set(candidates: dict[str, list[str]], routes: Iterable[str]) -> set[str]:
    return {symbol for route in routes for symbol in candidates.get(route, ())}


def _hits(symbols: Iterable[str], targets: set[str]) -> int:
    return len(set(symbols) & targets)


def _recall(hits: int, target_count: int) -> float | None:
    return hits / target_count if target_count else None


def _pool_quality(baseline, augmented, targets, valid):
    result = {}
    for key, pool in (("baseline", baseline), ("augmented", augmented)):
        count = len(valid.intersection(pool))
        result[f"{key}_evaluable"] = count
        result[f"{key}_precision"] = _hits(pool, targets) / count if count else None
    return result


def _random_expansion_metrics(
    baseline: set[str],
    added_candidates: set[str],
    targets: set[str],
    valid: set[str],
    valid_target_count: int,
) -> dict:
    """Compare added candidates with an equal-size draw from the remaining valid pool."""
    remaining_pool = valid - baseline
    added = added_candidates & valid
    remaining_targets = targets & remaining_pool
    if remaining_pool:
        expected_hits = len(added) * len(remaining_targets) / len(remaining_pool)
    elif not added:
        expected_hits = 0.0
    else:
        expected_hits = None
    expected_recall = (
        expected_hits / valid_target_count
        if expected_hits is not None and valid_target_count
        else None
    )
    actual_hits = len(added & targets)
    actual_recall = actual_hits / valid_target_count if valid_target_count else None
    return {
        "random_sample_count": len(added),
        "random_pool_count": len(remaining_pool),
        "random_pool_target_count": len(remaining_targets),
        "random_expected_hits": expected_hits,
        "random_expected_recall_increment": expected_recall,
        "random_excess_hits": (actual_hits - expected_hits if expected_hits is not None else None),
        "random_excess_recall": (
            actual_recall - expected_recall
            if actual_recall is not None and expected_recall is not None
            else None
        ),
    }


def _natural_row(
    comparison: str,
    scope: str,
    day: str,
    routes: dict[str, list[str]],
    targets: set[str],
    valid_targets: int,
    baseline_routes: tuple[str, ...],
    added_routes: tuple[str, ...],
    valid: set[str],
) -> dict:
    baseline = _route_candidate_set(routes, baseline_routes)
    augmented = _route_candidate_set(routes, (*baseline_routes, *added_routes))
    unique = augmented - baseline
    baseline_hits = _hits(baseline, targets)
    augmented_hits = _hits(augmented, targets)
    new_hits = _hits(unique, targets)
    count = len(unique & valid)
    random_metrics = _random_expansion_metrics(baseline, unique, targets, valid, valid_targets)
    return {
        **_pool_quality(baseline, augmented, targets, valid),
        "unique_evaluable": count,
        "unique_precision": new_hits / count if count else None,
        "unique_lift": new_hits * len(valid) / (count * valid_targets)
        if count and valid_targets
        else None,
        "repeated_hits": len(baseline & _route_candidate_set(routes, added_routes) & targets),
        "comparison": comparison,
        "scope": scope,
        "signal_date": day,
        "valid_targets": valid_targets,
        "baseline_routes": "|".join(baseline_routes),
        "added_routes": "|".join(added_routes),
        "baseline_candidate_count": len(baseline),
        "baseline_hits": baseline_hits,
        "baseline_recall": _recall(baseline_hits, valid_targets),
        "augmented_candidate_count": len(augmented),
        "augmented_hits": augmented_hits,
        "augmented_recall": _recall(augmented_hits, valid_targets),
        "unique_candidates_added": len(unique),
        "unique_target_hits_added": new_hits,
        "incremental_recall": _recall(new_hits, valid_targets),
        **random_metrics,
    }


def _fixed_row(
    comparison: str,
    scope: str,
    budget: int,
    day: str,
    routes: dict[str, list[str]],
    targets: set[str],
    valid_targets: int,
    master_routes: tuple[str, ...],
    baseline_routes: tuple[str, ...],
    added_routes: tuple[str, ...],
    valid: set[str] | None = None,
) -> dict:
    baseline_order = tuple(route for route in master_routes if route in baseline_routes)
    augmented_set = set(baseline_routes) | set(added_routes)
    augmented_order = tuple(route for route in master_routes if route in augmented_set)
    baseline = round_robin_candidates(routes, baseline_order, budget)
    augmented = round_robin_candidates(routes, augmented_order, budget)
    baseline_hits = _hits(baseline, targets)
    augmented_hits = _hits(augmented, targets)
    quality = {}
    if valid is not None:
        quality = _pool_quality(baseline, augmented, targets, valid)
        quality["new_hits"] = len((set(augmented) - set(baseline)) & targets)
        quality["displaced_hits"] = len((set(baseline) - set(augmented)) & targets)
    return {
        "comparison": comparison,
        "scope": scope,
        "budget": budget,
        "signal_date": day,
        "valid_targets": valid_targets,
        "baseline_routes": "|".join(baseline_routes),
        "added_routes": "|".join(added_routes),
        "baseline_candidate_count": len(baseline),
        "baseline_hits": baseline_hits,
        "baseline_recall": _recall(baseline_hits, valid_targets),
        "augmented_candidate_count": len(augmented),
        "augmented_hits": augmented_hits,
        "augmented_recall": _recall(augmented_hits, valid_targets),
        **quality,
        "net_target_hits": augmented_hits - baseline_hits,
        "delta_recall": (
            (augmented_hits - baseline_hits) / valid_targets if valid_targets else None
        ),
        "baseline_fill_rate": len(baseline) / budget if budget else None,
        "augmented_fill_rate": len(augmented) / budget if budget else None,
    }


def _comparison_summary(
    rows: list[dict],
    *,
    delta_field: str,
    block_length: int,
    bootstrap_iterations: int,
    random_seed: int,
) -> dict:
    paired = [row for row in rows if row[delta_field] is not None]
    if delta_field == "delta_recall":
        usable = [
            row
            for row in paired
            if row["baseline_fill_rate"] >= 1.0 and row["augmented_fill_rate"] >= 1.0
        ]
    else:
        usable = paired
    deltas = [float(row[delta_field]) for row in usable]
    interval = block_bootstrap_mean_interval(
        deltas,
        block_length=block_length,
        iterations=bootstrap_iterations,
        seed=random_seed,
    )
    interval["positive_day_fraction"] = (
        sum(value > 0 for value in deltas) / len(deltas) if deltas else None
    )
    interval["zero_day_fraction"] = (
        sum(value == 0 for value in deltas) / len(deltas) if deltas else None
    )
    interval["negative_day_fraction"] = (
        sum(value < 0 for value in deltas) / len(deltas) if deltas else None
    )
    if delta_field == "delta_recall":
        if rows and "crossed_cap" in rows[0]:
            interval["crossed_cap_days"] = sum(row["crossed_cap"] for row in rows)
            interval["mean_truncated_count"] = float(
                np.mean([row["truncated_count"] for row in rows])
            )
        paired_deltas = [float(row[delta_field]) for row in paired]
        paired_interval = block_bootstrap_mean_interval(
            paired_deltas,
            block_length=block_length,
            iterations=bootstrap_iterations,
            seed=random_seed,
        )
        interval["all_paired_observations"] = len(paired)
        interval["all_paired_mean"] = paired_interval["mean"]
        interval["all_paired_lower_95"] = paired_interval["lower_95"]
        interval["all_paired_upper_95"] = paired_interval["upper_95"]
        interval["underfilled_paired_days"] = len(paired) - len(usable)
        interval["mean_net_target_hits"] = (
            float(np.mean([row["net_target_hits"] for row in usable])) if usable else None
        )
        interval["mean_baseline_fill_rate"] = (
            float(np.mean([row["baseline_fill_rate"] for row in paired])) if paired else None
        )
        interval["mean_augmented_fill_rate"] = (
            float(np.mean([row["augmented_fill_rate"] for row in paired])) if paired else None
        )
    else:
        if rows and "unique_evaluable" in rows[0]:
            count = sum(row["unique_evaluable"] for row in rows)
            interval["unique_evaluable_days"] = sum(row["unique_evaluable"] > 0 for row in rows)
            interval["micro_unique_precision"] = (
                sum(row["unique_target_hits_added"] for row in rows) / count if count else None
            )
        interval["mean_unique_candidates_added"] = (
            float(np.mean([row["unique_candidates_added"] for row in usable])) if usable else None
        )
        interval["mean_unique_target_hits_added"] = (
            float(np.mean([row["unique_target_hits_added"] for row in usable])) if usable else None
        )
        interval["mean_random_sample_count"] = (
            float(np.mean([row["random_sample_count"] for row in usable])) if usable else None
        )
        interval["mean_random_expected_hits"] = (
            float(np.mean([row["random_expected_hits"] for row in usable])) if usable else None
        )
        interval["mean_random_expected_recall_increment"] = (
            float(
                np.mean(
                    [
                        row["random_expected_recall_increment"]
                        for row in usable
                        if row["random_expected_recall_increment"] is not None
                    ]
                )
            )
            if usable
            else None
        )
    for field in (
        "baseline_precision",
        "augmented_precision",
        "baseline_recall",
        "augmented_recall",
        "unique_precision",
        "unique_lift",
        "repeated_hits",
        "new_hits",
        "displaced_hits",
    ):
        values = [row[field] for row in usable if row.get(field) is not None]
        if rows and field in rows[0]:
            interval["mean_" + field] = float(np.mean(values)) if values else None
    return interval


def _daily_difference_summary(
    rows: list[dict],
    field: str,
    *,
    block_length: int,
    bootstrap_iterations: int,
    random_seed: int,
) -> dict:
    values = [float(row[field]) for row in rows if row[field] is not None]
    summary = block_bootstrap_mean_interval(
        values,
        block_length=block_length,
        iterations=bootstrap_iterations,
        seed=random_seed,
    )
    summary["positive_day_fraction"] = (
        sum(value > 0 for value in values) / len(values) if values else None
    )
    summary["zero_day_fraction"] = (
        sum(value == 0 for value in values) / len(values) if values else None
    )
    summary["negative_day_fraction"] = (
        sum(value < 0 for value in values) / len(values) if values else None
    )
    return summary


def _year_rows(natural_rows: list[dict], fixed_rows: list[dict]) -> list[dict]:
    grouped = {}
    for row in natural_rows:
        key = (row["comparison"], row["scope"], None, row["signal_date"][:4])
        grouped.setdefault(key, []).append(row)
    for row in fixed_rows:
        key = (row["comparison"], row["scope"], row["budget"], row["signal_date"][:4])
        grouped.setdefault(key, []).append(row)

    results = []
    ordered_groups = sorted(
        grouped.items(),
        key=lambda item: (
            item[0][0],
            item[0][1],
            -1 if item[0][2] is None else item[0][2],
            item[0][3],
        ),
    )
    for (comparison, scope, budget, year), rows in ordered_groups:
        recall_delta_key = "delta_recall" if budget is not None else "incremental_recall"
        paired = [row for row in rows if row[recall_delta_key] is not None]
        if budget is not None:
            usable = [
                row
                for row in paired
                if row["baseline_fill_rate"] >= 1.0 and row["augmented_fill_rate"] >= 1.0
            ]
        else:
            usable = paired
        deltas = [float(row[recall_delta_key]) for row in usable]
        paired_deltas = [float(row[recall_delta_key]) for row in paired]
        results.append(
            {
                "comparison": comparison,
                "scope": scope,
                "budget": budget,
                "year": year,
                "valid_days": len(usable),
                "all_paired_days": len(paired),
                "baseline_recall_mean": float(np.mean([row["baseline_recall"] for row in usable]))
                if usable
                else None,
                "augmented_recall_mean": float(np.mean([row["augmented_recall"] for row in usable]))
                if usable
                else None,
                "delta_recall_mean": float(np.mean(deltas)) if usable else None,
                "all_paired_delta_recall_mean": (
                    float(np.mean(paired_deltas)) if paired_deltas else None
                ),
                "positive_delta_day_fraction": (
                    sum(value > 0 for value in deltas) / len(deltas) if deltas else None
                ),
                "mean_net_target_hits": (
                    float(np.mean([row["net_target_hits"] for row in usable]))
                    if budget is not None and usable
                    else None
                ),
                "mean_random_sample_count": (
                    float(np.mean([row["random_sample_count"] for row in usable]))
                    if budget is None and usable
                    else None
                ),
                "mean_random_expected_hits": (
                    float(np.mean([row["random_expected_hits"] for row in usable]))
                    if budget is None and usable
                    else None
                ),
                "mean_random_hit_advantage": (
                    float(np.mean([row["random_excess_hits"] for row in usable]))
                    if budget is None and usable
                    else None
                ),
                "mean_random_expected_recall_increment": (
                    float(np.mean([row["random_expected_recall_increment"] for row in usable]))
                    if budget is None and usable
                    else None
                ),
                "mean_random_recall_advantage": (
                    float(np.mean([row["random_excess_recall"] for row in usable]))
                    if budget is None and usable
                    else None
                ),
                "random_hit_advantage_positive_day_fraction": (
                    sum(row["random_excess_hits"] > 0 for row in usable) / len(usable)
                    if budget is None and usable
                    else None
                ),
                "random_recall_advantage_positive_day_fraction": (
                    sum(row["random_excess_recall"] > 0 for row in usable) / len(usable)
                    if budget is None and usable
                    else None
                ),
            }
        )
    return results


def _rolling_rows(
    natural_rows: list[dict],
    fixed_rows: list[dict],
    window_length: int = DEFAULT_ROLLING_WINDOW,
) -> list[dict]:
    grouped = {}
    for row in natural_rows:
        key = (row["comparison"], row["scope"], None)
        grouped.setdefault(key, []).append(row)
    for row in fixed_rows:
        key = (row["comparison"], row["scope"], row["budget"])
        grouped.setdefault(key, []).append(row)

    results = []
    for (comparison, scope, budget), rows in sorted(
        grouped.items(), key=lambda item: (item[0][0], item[0][1], item[0][2] or 0)
    ):
        rows = sorted(rows, key=lambda row: row["signal_date"])
        delta_field = "incremental_recall" if budget is None else "delta_recall"
        if len(rows) < window_length:
            continue
        for start in range(len(rows) - window_length + 1):
            window = rows[start : start + window_length]
            deltas = [row[delta_field] for row in window if row[delta_field] is not None]
            random_advantages = [
                row["random_excess_recall"]
                for row in window
                if budget is None and row["random_excess_recall"] is not None
            ]
            results.append(
                {
                    "comparison": comparison,
                    "scope": scope,
                    "budget": budget,
                    "window_length_days": window_length,
                    "window_start": window[0]["signal_date"],
                    "window_end": window[-1]["signal_date"],
                    "valid_days": len(deltas),
                    "mean_delta_recall": float(np.mean(deltas)) if deltas else None,
                    "positive_delta_day_fraction": (
                        sum(value > 0 for value in deltas) / len(deltas) if deltas else None
                    ),
                    "mean_random_recall_advantage": (
                        float(np.mean(random_advantages)) if random_advantages else None
                    ),
                    "fully_filled_days": sum(
                        row.get("baseline_fill_rate", 0) >= 1.0
                        and row.get("augmented_fill_rate", 0) >= 1.0
                        for row in window
                    ),
                }
            )
    return results


def _event_cluster_rows(natural_rows: list[dict], event_clusters_path: Path) -> list[dict]:
    with event_clusters_path.open("r", encoding="utf-8-sig", newline="") as stream:
        clusters = list(csv.DictReader(stream))
    grouped = {}
    for row in natural_rows:
        grouped.setdefault((row["comparison"], row["scope"]), []).append(row)

    results = []
    for (comparison, scope), rows in sorted(grouped.items()):
        rows = sorted(rows, key=lambda row: row["signal_date"])
        full_mean = float(np.mean([row["incremental_recall"] for row in rows])) if rows else None
        for cluster in clusters:
            start = cluster["start_date"]
            end = cluster["end_date"]
            cluster_rows = [row for row in rows if start <= row["signal_date"] <= end]
            if not cluster_rows:
                continue
            excluded_dates = {row["signal_date"] for row in cluster_rows}
            remaining = [row for row in rows if row["signal_date"] not in excluded_dates]
            results.append(
                {
                    "comparison": comparison,
                    "scope": scope,
                    "cluster_id": cluster["cluster_id"],
                    "cluster_start": start,
                    "cluster_end": end,
                    "cluster_signal_days": len(cluster_rows),
                    "cluster_unique_target_hits": sum(
                        row["unique_target_hits_added"] for row in cluster_rows
                    ),
                    "full_mean_incremental_recall": full_mean,
                    "leave_cluster_out_mean_incremental_recall": (
                        float(np.mean([row["incremental_recall"] for row in remaining]))
                        if remaining
                        else None
                    ),
                    "incremental_recall_change": (
                        float(np.mean([row["incremental_recall"] for row in remaining])) - full_mean
                        if remaining and full_mean is not None
                        else None
                    ),
                    "leave_cluster_out_random_recall_advantage": (
                        float(np.mean([row["random_excess_recall"] for row in remaining]))
                        if remaining
                        else None
                    ),
                }
            )
    return results


def _percent(value):
    return "NA" if value is None else f"{value:.2%}"


def _number(value):
    return "NA" if value is None else f"{value:.2f}"


def _render_report(summary: list[dict], years: list[dict], manifest: dict) -> str:
    table_rows = []
    for item in summary:
        table_rows.append(
            "<tr>"
            f"<td>{html.escape(item['comparison'])}</td>"
            f"<td>{html.escape(item['scope'])}</td>"
            f"<td>{item.get('budget') or 'Natural'}</td>"
            f"<td>{item['observations']}</td>"
            f"<td>{item.get('all_paired_observations', item['observations'])}</td>"
            f"<td>{_percent(item['mean'])}</td>"
            f"<td>{_percent(item.get('all_paired_mean', item['mean']))}</td>"
            f"<td>{_percent(item['lower_95'])} – {_percent(item['upper_95'])}</td>"
            f"<td>{_number(item.get('mean_unique_candidates_added'))}</td>"
            f"<td>{_number(item.get('mean_unique_target_hits_added'))}</td>"
            f"<td>{_percent(item['positive_day_fraction'])}</td>"
            f"<td>{_number(item.get('mean_net_target_hits'))}</td>"
            f"<td>{_percent(item.get('mean_unique_precision'))}</td>"
            f"<td>{_number(item.get('mean_unique_lift'))}</td>"
            f"<td>{_percent(item.get('mean_baseline_precision'))}</td>"
            f"<td>{_percent(item.get('mean_augmented_precision'))}</td>"
            f"<td>{_percent(item.get('mean_baseline_recall'))}</td>"
            f"<td>{_percent(item.get('mean_augmented_recall'))}</td>"
            f"<td>{_number(item.get('mean_new_hits'))}</td>"
            f"<td>{_number(item.get('mean_displaced_hits'))}</td>"
            f"<td>{_percent(item.get('mean_baseline_fill_rate'))}</td>"
            f"<td>{_percent(item.get('mean_augmented_fill_rate'))}</td>"
            "</tr>"
        )
    year_rows = []
    for item in years:
        year_rows.append(
            "<tr>"
            f"<td>{html.escape(item['comparison'])}</td>"
            f"<td>{html.escape(item['scope'])}</td>"
            f"<td>{item['budget'] if item['budget'] is not None else 'Natural'}</td>"
            f"<td>{item['year']}</td><td>{item['valid_days']}</td><td>{item['all_paired_days']}</td>"
            f"<td>{_percent(item['baseline_recall_mean'])}</td>"
            f"<td>{_percent(item['augmented_recall_mean'])}</td>"
            f"<td>{_percent(item['delta_recall_mean'])}</td>"
            f"<td>{_percent(item['all_paired_delta_recall_mean'])}</td>"
            f"<td>{_percent(item['positive_delta_day_fraction'])}</td>"
            f"<td>{item['mean_net_target_hits'] if item['mean_net_target_hits'] is not None else 'NA'}</td>"
            f"<td>{_number(item['mean_random_sample_count'])}</td>"
            f"<td>{_number(item['mean_random_expected_hits'])}</td>"
            f"<td>{_number(item['mean_random_hit_advantage'])}</td>"
            f"<td>{_percent(item['mean_random_expected_recall_increment'])}</td>"
            f"<td>{_percent(item['mean_random_recall_advantage'])}</td>"
            f"<td>{_percent(item['random_hit_advantage_positive_day_fraction'])}</td>"
            f"<td>{_percent(item['random_recall_advantage_positive_day_fraction'])}</td>"
            "</tr>"
        )
    random_rows = []
    for item in summary:
        if item.get("budget") is not None:
            continue
        random_rows.append(
            "<tr>"
            f"<td>{html.escape(item['comparison'])}</td>"
            f"<td>{item['random_control_observations']}</td>"
            f"<td>{_number(item['mean_random_sample_count'])}</td>"
            f"<td>{_number(item['mean_unique_target_hits_added'])}</td>"
            f"<td>{_number(item['mean_random_expected_hits'])}</td>"
            f"<td>{_number(item['mean_random_hit_advantage'])}</td>"
            f"<td>{_number(item['random_hit_advantage_lower_95'])} to {_number(item['random_hit_advantage_upper_95'])}</td>"
            f"<td>{_percent(item['mean_random_expected_recall_increment'])}</td>"
            f"<td>{_percent(item['mean_random_recall_advantage'])}</td>"
            f"<td>{_percent(item['random_recall_advantage_lower_95'])} to {_percent(item['random_recall_advantage_upper_95'])}</td>"
            f"<td>{_percent(item['random_hit_advantage_positive_day_fraction'])}</td>"
            "</tr>"
        )
    methodology = html.escape(json.dumps(manifest["methodology"], ensure_ascii=False, indent=2))
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><title>召回增量与固定预算评估</title>
<style>
body{{font:14px/1.55 Segoe UI,Microsoft YaHei,sans-serif;margin:28px;background:#f4f6f8;color:#17212b}}
main{{max-width:1500px;margin:auto}} h1{{font-size:24px}} h2{{font-size:19px;margin-top:32px}}
p{{color:#52616b}} table{{border-collapse:collapse;background:white;width:100%;font-variant-numeric:tabular-nums;margin:12px 0 22px}}
th,td{{padding:8px;border-bottom:1px solid #d9e0e5;text-align:right;white-space:nowrap}}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}
th{{background:#e9eef1;color:#344854;position:sticky;top:0}} details{{margin:18px 0}} pre{{white-space:pre-wrap;background:white;padding:14px}}
</style><main><h1>召回策略增量评估</h1>
<p>Run {html.escape(manifest["run_id"])} · 标签 {html.escape(manifest["dataset_version"])} · 日期 {html.escape(manifest["period"][0])} 至 {html.escape(manifest["period"][1])}</p>
<p>自然扩容增加等数量随机扩容对照。随机对照保留基线候选，并从剩余有效评价股票中按策略新增可评价候选数抽样，报告其精确数学期望，不实际生成随机名单。标签在候选清单冻结后读取，差值区间采用连续 20 个交易日移动区块自助法。</p>
<h2>等数量随机扩容对照</h2><table><thead><tr><th>对照</th><th>有效日</th><th>随机名额</th><th>策略新增命中</th><th>随机期望命中</th><th>命中优势</th><th>命中优势 95% 区间</th><th>随机期望 Recall 增量</th><th>Recall 优势</th><th>Recall 优势 95% 区间</th><th>命中优势为正的日比例</th></tr></thead><tbody>{"".join(random_rows)}</tbody></table>
<h2>自然扩容与固定预算增量</h2><table><thead><tr><th>对照</th><th>范围</th><th>预算</th><th>双方填满日</th><th>全部配对日</th><th>主样本平均增量 Recall</th><th>全部配对日平均差</th><th>主样本 95% 区间</th><th>日均独有候选</th><th>日均新增达标命中</th><th>正增量日比例</th><th>日均净增命中</th><th>独有精度</th><th>独有 Lift</th><th>基线精度</th><th>实验精度</th><th>基线召回率</th><th>实验召回率</th><th>入池新增命中</th><th>挤出命中</th><th>基线填充</th><th>实验填充</th></tr></thead><tbody>{"".join(table_rows)}</tbody></table>
<h2>年度稳定性</h2><table><thead><tr><th>对照</th><th>范围</th><th>预算</th><th>年份</th><th>双方填满日</th><th>全部配对日</th><th>基线 Recall</th><th>实验 Recall</th><th>主样本增量 Recall</th><th>全部配对日平均差</th><th>正增量日比例</th><th>日均净增命中</th><th>随机名额</th><th>随机期望命中</th><th>新增命中优势</th><th>随机期望 Recall 增量</th><th>Recall 优势</th><th>命中优势正日占比</th><th>Recall 优势正日占比</th></tr></thead><tbody>{"".join(year_rows)}</tbody></table>
<p>252 个连续成熟信号日的滚动结果见 <code>rolling_stability.csv</code>。如本次提供压力事件簇文件，逐簇剔除结果见 <code>event_cluster_stability.csv</code>。</p>
<details><summary>实验设计与可复现配置</summary><pre>{methodology}</pre></details>
<p>本报告是历史数据上的增量研究，不构成发布结论。时间区间已参与策略筛选，因此年份分组不等于独立样本外。</p>
</main></html>"""


def evaluate_incremental_recall(
    recall_dir: Path,
    dataset_root: Path,
    *,
    output_root: Path | None = None,
    event_clusters_path: Path | None = None,
    strategies: tuple[str, ...] = DEFAULT_STRATEGIES,
    baseline_routes: tuple[str, ...] | None = None,
    top_k: int = 100,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    block_length: int = DEFAULT_BLOCK_LENGTH,
    bootstrap_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> Path:
    """Write versioned natural-increment and fixed-budget evaluations."""
    recall_dir = Path(recall_dir).resolve()
    dataset_root = Path(dataset_root).resolve()
    output_root = evaluation_output_root(recall_dir, dataset_root, output_root)
    if top_k <= 0 or not strategies or len(set(strategies)) != len(strategies):
        raise ValueError("top_k must be positive and strategies must be unique")
    if not budgets or any(budget <= 0 for budget in budgets):
        raise ValueError("budgets must contain positive integers")
    if block_length <= 0 or bootstrap_iterations <= 0:
        raise ValueError("bootstrap settings must be positive")
    if event_clusters_path is not None:
        event_clusters_path = Path(event_clusters_path).resolve()
        if not event_clusters_path.is_file():
            raise FileNotFoundError(
                f"Pressure event cluster file is missing: {event_clusters_path}"
            )

    recall_manifest = _read_json(recall_dir / "manifest.json")
    dataset_manifest = _read_json(dataset_root / "manifest.json")
    if recall_manifest.get("stage") != "stage1" or recall_manifest.get("status") != "complete":
        raise ValueError("A complete stage1 manifest is required")
    if dataset_manifest.get("dataset_version") is None:
        raise ValueError("Evaluation dataset manifest has no version")
    factor_catalog = _read_json(recall_dir / "factor_catalog.json")
    all_routes = tuple(sorted(item["name"] for item in factor_catalog))
    unknown = sorted(set(strategies) - set(all_routes))
    if unknown:
        raise ValueError(f"Requested routes are absent from this run: {unknown}")
    if len(all_routes) < len(strategies):
        raise ValueError("The recall run has fewer routes than the selected group")

    candidates_by_day, candidate_fingerprint = _load_candidates(
        recall_dir, recall_manifest, list(all_routes), top_k
    )
    aliases = dataset_manifest.get("symbol_aliases", {})
    if aliases:
        for daily in candidates_by_day.values():
            for route, names in daily.items():
                daily[route] = list(dict.fromkeys(aliases.get(s, s) for s in names))
    valid_symbols = {}
    targets_by_day, valid_labels_by_day, target_counts_by_day, label_hashes = _load_daily_targets(
        dataset_root, dataset_manifest, set(candidates_by_day), valid_symbols=valid_symbols
    )
    day_keys = sorted(candidates_by_day)
    start_day = date.fromisoformat(f"{day_keys[0][:4]}-{day_keys[0][4:6]}-{day_keys[0][6:8]}")
    end_day = date.fromisoformat(f"{day_keys[-1][:4]}-{day_keys[-1][4:6]}-{day_keys[-1][6:8]}")
    period_dates = day_keys
    valid_days = [
        day
        for day in period_dates
        if valid_labels_by_day.get(f"{day[:4]}-{day[4:6]}-{day[6:8]}", 0) > 0
    ]
    if not valid_days:
        raise ValueError("No candidate dates overlap mature evaluation labels")

    day_data = {}
    for day_key in valid_days:
        day = f"{day_key[:4]}-{day_key[4:6]}-{day_key[6:8]}"
        labels = targets_by_day.get(day, set())
        routes = candidates_by_day[day_key]
        target_count = target_counts_by_day[day]
        day_data[day] = (routes, labels, target_count)

    natural_rows = []
    fixed_rows = []
    comparisons = _comparison_specs(strategies, all_routes, budgets, baseline_routes)

    for comparison in comparisons:
        natural_by_day = []
        fixed_by_budget = {budget: [] for budget in comparison["budgets"]}
        for day, (routes, targets, target_count) in day_data.items():
            natural = _natural_row(
                comparison["comparison"],
                comparison["scope"],
                day,
                routes,
                targets,
                target_count,
                comparison["baseline_routes"],
                comparison["added_routes"],
                valid_symbols[day],
            )
            natural_rows.append(natural)
            natural_by_day.append(natural)
            for budget in comparison["budgets"]:
                fixed = _fixed_row(
                    comparison["comparison"],
                    comparison["scope"],
                    budget,
                    day,
                    routes,
                    targets,
                    target_count,
                    comparison["master_routes"],
                    comparison["baseline_routes"],
                    comparison["added_routes"],
                    valid_symbols[day],
                )
                fixed["truncated_count"] = (
                    natural["augmented_candidate_count"] - fixed["augmented_candidate_count"]
                )
                fixed["crossed_cap"] = int(
                    natural["baseline_candidate_count"] < budget and fixed["truncated_count"] > 0
                )
                fixed_rows.append(fixed)
                fixed_by_budget[budget].append(fixed)

    natural_summary = []
    for comparison in comparisons:
        rows = [row for row in natural_rows if row["comparison"] == comparison["comparison"]]
        summary = _comparison_summary(
            rows,
            delta_field="incremental_recall",
            block_length=block_length,
            bootstrap_iterations=bootstrap_iterations,
            random_seed=random_seed,
        )
        hit_advantage = _daily_difference_summary(
            rows,
            "random_excess_hits",
            block_length=block_length,
            bootstrap_iterations=bootstrap_iterations,
            random_seed=random_seed,
        )
        recall_advantage = _daily_difference_summary(
            rows,
            "random_excess_recall",
            block_length=block_length,
            bootstrap_iterations=bootstrap_iterations,
            random_seed=random_seed,
        )
        summary.update(
            {
                "random_control_observations": hit_advantage["observations"],
                "mean_random_hit_advantage": hit_advantage["mean"],
                "random_hit_advantage_lower_95": hit_advantage["lower_95"],
                "random_hit_advantage_upper_95": hit_advantage["upper_95"],
                "random_hit_advantage_positive_day_fraction": hit_advantage[
                    "positive_day_fraction"
                ],
                "random_hit_advantage_zero_day_fraction": hit_advantage["zero_day_fraction"],
                "random_hit_advantage_negative_day_fraction": hit_advantage[
                    "negative_day_fraction"
                ],
                "mean_random_recall_advantage": recall_advantage["mean"],
                "random_recall_advantage_lower_95": recall_advantage["lower_95"],
                "random_recall_advantage_upper_95": recall_advantage["upper_95"],
                "random_recall_advantage_positive_day_fraction": recall_advantage[
                    "positive_day_fraction"
                ],
                "random_recall_advantage_zero_day_fraction": recall_advantage["zero_day_fraction"],
                "random_recall_advantage_negative_day_fraction": recall_advantage[
                    "negative_day_fraction"
                ],
            }
        )
        natural_summary.append({**comparison, **summary, "budget": None})
    fixed_summary = []
    for comparison in comparisons:
        for budget in comparison["budgets"]:
            rows = [
                row
                for row in fixed_rows
                if row["comparison"] == comparison["comparison"] and row["budget"] == budget
            ]
            summary = _comparison_summary(
                rows,
                delta_field="delta_recall",
                block_length=block_length,
                bootstrap_iterations=bootstrap_iterations,
                random_seed=random_seed,
            )
            fixed_summary.append({**comparison, **summary, "budget": budget})

    year_rows = _year_rows(natural_rows, fixed_rows)
    rolling_rows = _rolling_rows(natural_rows, fixed_rows)
    event_cluster_rows = (
        _event_cluster_rows(natural_rows, event_clusters_path)
        if event_clusters_path is not None
        else []
    )
    all_summary = natural_summary + fixed_summary
    dataset_manifest_hash = sha256_file(dataset_root / "manifest.json")
    recall_manifest_hash = sha256_file(recall_dir / "manifest.json")
    methodology = {
        "design_version": 5,
        "selected_strategies": list(strategies),
        "explicit_baseline_routes": list(baseline_routes) if baseline_routes else None,
        "all_run_strategies": list(all_routes),
        "candidate_top_k": top_k,
        "budgets": list(budgets),
        "candidate_merge": "round robin by ascending strategy name, then rank ascending; de-duplicate by symbol",
        "daily_summary_aggregation": "equal weight across mature signal dates with at least one valid label",
        "label": "adjusted_T5_close_over_T1_high_above_3pct_with_execution_filters"
        if dataset_manifest["dataset_version"] == "v2"
        else "future_adjusted_close_return_over_5_trading_sessions_strictly_greater_than_3_percent",
        "natural_increment": "new target hits not found in baseline divided by that day's recall-target count",
        "random_expansion_control": {
            "candidate_count": "number of new candidates with valid evaluation labels",
            "sampling_pool": "valid evaluation universe after excluding all baseline candidates",
            "expected_hits": "candidate_count * remaining_target_count / remaining_universe_count",
            "hit_advantage": "actual new target hits - expected random new target hits",
            "recall_advantage": "actual incremental recall - expected random incremental recall",
            "interpretation": "exact hypergeometric expectation; no random candidates are generated and labels are read only after candidate manifests are frozen",
            "confidence_interval": "moving-block bootstrap on chronological paired daily differences, using the same block length, iterations, and seed as the recall interval",
        },
        "fixed_budget_delta": "augmented Recall@B minus baseline Recall@B; compare the same signal days",
        "fixed_budget_primary_sample": "dates when both baseline and augmented candidate lists fill B; all paired dates are reported separately as sensitivity diagnostics",
        "bootstrap": {
            "method": "moving block bootstrap on chronological paired daily deltas",
            "block_length_trading_days": block_length,
            "iterations": bootstrap_iterations,
            "seed": random_seed,
            "interval": "percentile 95 percent",
        },
        "rolling_stability": {
            "window_signal_days": DEFAULT_ROLLING_WINDOW,
            "step_signal_days": 1,
            "fixed_budget_underfill": "all paired daily deltas are shown; fully filled days are counted separately",
        },
        "pressure_event_cluster_stability": (
            {
                "input": str(event_clusters_path),
                "sha256": sha256_file(event_clusters_path),
                "method": "recompute mean natural Recall increment after excluding each S2/S3 event cluster",
            }
            if event_clusters_path is not None
            else None
        ),
        "oos_status": "2021-2025 dates were previously used in strategy evaluation and selection; annual slices are robustness diagnostics, not independent OOS",
    }
    analysis_payload = {
        "dataset_manifest_sha256": dataset_manifest_hash,
        "recall_manifest_sha256": recall_manifest_hash,
        "evaluation_code_sha256": sha256_file(Path(__file__)),
        "candidate_fingerprint": candidate_fingerprint,
        "label_fingerprints": label_hashes,
        "event_clusters_sha256": (
            sha256_file(event_clusters_path) if event_clusters_path is not None else None
        ),
        "methodology": methodology,
    }
    evaluation_id = hashlib.sha256(
        json.dumps(analysis_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    output_root.mkdir(parents=True, exist_ok=True)
    result_root = output_root / evaluation_id
    if result_root.exists():
        raise FileExistsError(f"Incremental evaluation already exists: {result_root}")
    temporary_root = Path(
        tempfile.mkdtemp(prefix=f".{evaluation_id}.building-", dir=str(output_root))
    )
    try:
        write_csv(temporary_root / "natural_increment_daily.csv", NATURAL_FIELDS, natural_rows)
        write_csv(temporary_root / "fixed_budget_daily.csv", FIXED_FIELDS, fixed_rows)
        write_csv(temporary_root / "annual_stability.csv", YEAR_FIELDS, year_rows)
        write_csv(temporary_root / "rolling_stability.csv", ROLLING_FIELDS, rolling_rows)
        if event_clusters_path is not None:
            write_csv(
                temporary_root / "event_cluster_stability.csv",
                EVENT_CLUSTER_FIELDS,
                event_cluster_rows,
            )

        summary_fields = [
            "comparison",
            "scope",
            "budget",
            "observations",
            "all_paired_observations",
            "underfilled_paired_days",
            "mean",
            "lower_95",
            "upper_95",
            "all_paired_mean",
            "all_paired_lower_95",
            "all_paired_upper_95",
            "mean_baseline_precision",
            "mean_augmented_precision",
            "mean_baseline_recall",
            "mean_augmented_recall",
            "mean_unique_precision",
            "mean_unique_lift",
            "mean_repeated_hits",
            "mean_new_hits",
            "mean_displaced_hits",
            "crossed_cap_days",
            "mean_truncated_count",
            "unique_evaluable_days",
            "micro_unique_precision",
            "mean_unique_candidates_added",
            "mean_unique_target_hits_added",
            "mean_random_sample_count",
            "mean_random_expected_hits",
            "mean_random_expected_recall_increment",
            "random_control_observations",
            "mean_random_hit_advantage",
            "random_hit_advantage_lower_95",
            "random_hit_advantage_upper_95",
            "random_hit_advantage_positive_day_fraction",
            "random_hit_advantage_zero_day_fraction",
            "random_hit_advantage_negative_day_fraction",
            "mean_random_recall_advantage",
            "random_recall_advantage_lower_95",
            "random_recall_advantage_upper_95",
            "random_recall_advantage_positive_day_fraction",
            "random_recall_advantage_zero_day_fraction",
            "random_recall_advantage_negative_day_fraction",
            "positive_day_fraction",
            "zero_day_fraction",
            "negative_day_fraction",
            "mean_net_target_hits",
            "mean_baseline_fill_rate",
            "mean_augmented_fill_rate",
        ]
        write_csv(temporary_root / "summary.csv", summary_fields, all_summary)
        write_json(
            temporary_root / "summary.json",
            {
                "evaluation_id": evaluation_id,
                "run_id": recall_manifest["run_id"],
                "dataset_version": dataset_manifest["dataset_version"],
                "period": [start_day.isoformat(), end_day.isoformat()],
                "mature_signal_days": len(day_data),
                "summary": all_summary,
                "rolling_window_days": DEFAULT_ROLLING_WINDOW,
                "rolling_windows": len(rolling_rows),
                "event_cluster_rows": len(event_cluster_rows),
                "methodology": methodology,
            },
        )
        report_manifest = {
            "evaluation_id": evaluation_id,
            "run_id": recall_manifest["run_id"],
            "dataset_version": dataset_manifest["dataset_version"],
            "period": [start_day.isoformat(), end_day.isoformat()],
            "rolling_window_days": DEFAULT_ROLLING_WINDOW,
            "rolling_windows": len(rolling_rows),
            "event_cluster_rows": len(event_cluster_rows),
            "methodology": methodology,
        }
        (temporary_root / "report.html").write_text(
            _render_report(all_summary, year_rows, report_manifest), encoding="utf-8"
        )
        output_hashes = {
            path.name: sha256_file(path)
            for path in sorted(temporary_root.iterdir())
            if path.is_file() and path.name != "manifest.json"
        }
        manifest = {
            "schema_version": 1,
            "evaluation_id": evaluation_id,
            "stage": "recall_incremental_evaluation",
            "status": "complete",
            "run_id": recall_manifest["run_id"],
            "dataset_version": dataset_manifest["dataset_version"],
            "period": [start_day.isoformat(), end_day.isoformat()],
            "mature_signal_days": len(day_data),
            "all_routes": list(all_routes),
            "selected_strategies": list(strategies),
            "dataset_manifest_sha256": dataset_manifest_hash,
            "recall_manifest_sha256": recall_manifest_hash,
            "evaluation_code_sha256": analysis_payload["evaluation_code_sha256"],
            "candidate_files_fingerprint": candidate_fingerprint,
            "label_file_hashes": label_hashes,
            "event_clusters_sha256": (
                sha256_file(event_clusters_path) if event_clusters_path is not None else None
            ),
            "methodology": methodology,
            "outputs": output_hashes,
        }
        write_json(temporary_root / "manifest.json", manifest)
        output_root.mkdir(parents=True, exist_ok=True)
        os.replace(temporary_root, result_root)
    except BaseException:
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise
    return result_root


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recall-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--event-clusters", type=Path)
    parser.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES))
    parser.add_argument("--baseline-routes", nargs="+")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--budgets", nargs="+", type=int, default=list(DEFAULT_BUDGETS))
    parser.add_argument("--block-length", type=int, default=DEFAULT_BLOCK_LENGTH)
    parser.add_argument("--bootstrap-iterations", type=int, default=DEFAULT_BOOTSTRAP_ITERATIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    args = parser.parse_args(argv)
    result = evaluate_incremental_recall(
        args.recall_dir,
        args.dataset_root,
        output_root=args.output_root,
        event_clusters_path=args.event_clusters,
        strategies=tuple(args.strategies),
        baseline_routes=tuple(args.baseline_routes) if args.baseline_routes else None,
        top_k=args.top_k,
        budgets=tuple(args.budgets),
        block_length=args.block_length,
        bootstrap_iterations=args.bootstrap_iterations,
        random_seed=args.seed,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
