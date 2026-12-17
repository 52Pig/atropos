"""Evaluate sell-pressure gate candidates and their fixed-budget value vs momentum."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import shutil
import tempfile
from collections import defaultdict
from datetime import date
from pathlib import Path

from .incremental_evaluation import (
    DEFAULT_BLOCK_LENGTH,
    DEFAULT_BOOTSTRAP_ITERATIONS,
    DEFAULT_RANDOM_SEED,
    _fixed_row,
    _load_daily_targets,
    _manifest_file_hash,
    block_bootstrap_mean_interval,
)
from .label_evaluation import _evaluate_day
from .storage import evaluation_output_root, sha256_file, write_csv, write_json

BASELINE_ROUTE = "momentum_60_skip_1"
BASELINE_RUN = "533d9028d4007fe665e7"
TOP_N = 100
GATE_ORDER = [
    *(f"sell_pressure_G{index}" for index in range(9)),
    "sell_pressure_decay_G9",
    "sell_pressure_decay_G10",
    "sell_pressure_decay_G11",
    "sell_pressure_absorption_G9",
    "sell_pressure_absorption_G10_V_lt_1",
    "sell_pressure_absorption_G10_V_ge_1",
    "sell_pressure_absorption_G11",
]
SINGLE_FIELDS = [
    "strategy",
    "signal_date",
    "label_status",
    "evaluation_universe_size",
    "recall_target_count",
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
INCREMENTAL_FIELDS = [
    "comparison",
    "signal_date",
    "valid_targets",
    "baseline_candidate_count",
    "baseline_hits",
    "baseline_recall",
    "augmented_candidate_count",
    "augmented_hits",
    "augmented_recall",
    "net_target_hits",
    "delta_recall",
    "baseline_fill_rate",
    "augmented_fill_rate",
]


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _read_label_days(path: Path, included_days: set[str]) -> dict[str, list[dict]]:
    by_day: dict[str, list[dict]] = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            signal_day = row["signal_date"]
            if signal_day in included_days:
                by_day[signal_day].append(row)
    return by_day


def _read_ranked(path: Path, aliases: dict[str, str], limit: int) -> list[str]:
    rows = _read_csv(path)
    rows = [row for row in rows if row.get("side") == "long" and int(row.get("rank", 0)) <= limit]
    rows.sort(key=lambda row: (int(row["rank"]), row["symbol"]))
    result = []
    seen = set()
    for row in rows:
        symbol = aliases.get(row["symbol"], row["symbol"])
        if symbol not in seen:
            seen.add(symbol)
            result.append(symbol)
    return result


def _mean(rows: list[dict], field: str):
    values = [float(row[field]) for row in rows if row.get(field) not in (None, "")]
    return sum(values) / len(values) if values else None


def _single_summary(rows: list[dict], route: str, year: str | None = None) -> dict:
    evaluated = [row for row in rows if row["label_status"] == "valid"]
    total_hits = sum(int(row["recall_target_hits"]) for row in evaluated)
    total_targets = sum(int(row["recall_target_count"]) for row in evaluated)
    total_candidates = sum(int(row["evaluable_candidate_count"]) for row in evaluated)
    total_universe = sum(int(row["evaluation_universe_size"]) for row in evaluated)
    return {
        "strategy": route,
        "year": year or "all",
        "evaluated_days": len(evaluated),
        "not_evaluated_days": len(rows) - len(evaluated),
        "candidate_count_mean": _mean(evaluated, "candidate_count"),
        "precision_mean": _mean(evaluated, "precision_recall_target"),
        "recall_mean": _mean(evaluated, "recall_recall_target"),
        "lift_mean": _mean(evaluated, "lift_recall_target"),
        "rank_target_coverage_mean": _mean(evaluated, "rank_target_coverage"),
        "candidate_return_5d_mean": _mean(evaluated, "candidate_return_5d_mean"),
        "universe_return_5d_mean": _mean(evaluated, "universe_return_5d_mean"),
        "candidate_return_excess_5d_mean": _mean(evaluated, "candidate_return_excess_5d_mean"),
        "micro_precision": total_hits / total_candidates if total_candidates else None,
        "micro_recall": total_hits / total_targets if total_targets else None,
        "micro_lift": (
            (total_hits / total_candidates) / (total_targets / total_universe)
            if total_candidates and total_universe and total_targets
            else None
        ),
    }


def _fixed_summary(
    comparison: str, rows: list[dict], block_length: int, iterations: int, seed: int
) -> dict:
    paired = [row for row in rows if row["delta_recall"] not in (None, "")]
    full = [
        row
        for row in paired
        if float(row["baseline_fill_rate"]) >= 1 and float(row["augmented_fill_rate"]) >= 1
    ]
    all_interval = block_bootstrap_mean_interval(
        [float(row["delta_recall"]) for row in paired],
        block_length=block_length,
        iterations=iterations,
        seed=seed,
    )
    full_interval = block_bootstrap_mean_interval(
        [float(row["delta_recall"]) for row in full],
        block_length=block_length,
        iterations=iterations,
        seed=seed,
    )
    return {
        "comparison": comparison,
        "all_paired_days": len(paired),
        "both_fill_100_days": len(full),
        "underfilled_days": len(paired) - len(full),
        "baseline_recall_full_fill_mean": _mean(full, "baseline_recall"),
        "augmented_recall_full_fill_mean": _mean(full, "augmented_recall"),
        "delta_recall_full_fill_mean": full_interval["mean"],
        "delta_recall_full_fill_ci95_low": full_interval["lower_95"],
        "delta_recall_full_fill_ci95_high": full_interval["upper_95"],
        "net_hits_full_fill": sum(int(row["net_target_hits"]) for row in full),
        "mean_net_hits_full_fill": _mean(full, "net_target_hits"),
        "baseline_fill_rate_all_days": _mean(paired, "baseline_fill_rate"),
        "augmented_fill_rate_all_days": _mean(paired, "augmented_fill_rate"),
        "delta_recall_all_paired_mean": all_interval["mean"],
        "delta_recall_all_paired_ci95_low": all_interval["lower_95"],
        "delta_recall_all_paired_ci95_high": all_interval["upper_95"],
        "net_hits_all_paired": sum(int(row["net_target_hits"]) for row in paired),
        "negative_delta_fraction_full_fill": (
            sum(float(row["delta_recall"]) < 0 for row in full) / len(full) if full else None
        ),
    }


def _report_html(single_rows: list[dict], fixed_rows: list[dict], run_id: str) -> str:
    def value(item, key, percentage=False):
        raw = item.get(key)
        if raw in (None, ""):
            return "NA"
        return f"{float(raw):.3%}" if percentage else f"{float(raw):.4f}"

    single_html = "".join(
        "<tr>"
        f"<td>{html.escape(row['strategy'])}</td><td>{row['evaluated_days']}</td>"
        f"<td>{value(row, 'candidate_count_mean')}</td><td>{value(row, 'precision_mean', True)}</td>"
        f"<td>{value(row, 'recall_mean', True)}</td><td>{value(row, 'lift_mean')}</td>"
        f"<td>{value(row, 'rank_target_coverage_mean', True)}</td>"
        f"<td>{value(row, 'candidate_return_excess_5d_mean', True)}</td></tr>"
        for row in single_rows
    )
    fixed_html = "".join(
        "<tr>"
        f"<td>{html.escape(row['comparison'])}</td><td>{row['both_fill_100_days']}</td>"
        f"<td>{value(row, 'baseline_recall_full_fill_mean', True)}</td>"
        f"<td>{value(row, 'augmented_recall_full_fill_mean', True)}</td>"
        f"<td>{value(row, 'delta_recall_full_fill_mean', True)}</td>"
        f"<td>{row['net_hits_full_fill']}</td>"
        f"<td>{value(row, 'delta_recall_full_fill_ci95_low', True)} .. {value(row, 'delta_recall_full_fill_ci95_high', True)}</td></tr>"
        for row in fixed_rows
    )
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>抛压门槛配对评价</title>
<style>body{{font:14px/1.5 Segoe UI,Microsoft YaHei,sans-serif;margin:28px;background:#f4f6f8;color:#17212b}}main{{max-width:1600px;margin:auto}}table{{border-collapse:collapse;background:white;width:100%;font-variant-numeric:tabular-nums;margin:12px 0 24px}}th,td{{padding:8px;border-bottom:1px solid #d9e0e5;text-align:right}}th{{background:#edf1f3;position:sticky;top:0}}td:first-child,th:first-child{{text-align:left}}h1{{font-size:23px}}h2{{font-size:18px;margin-top:30px}}p{{color:#52616b}}</style>
<main><h1>抛压策略门槛评价</h1><p>运行 {html.escape(run_id)}，标准标签 v2，信号候选先冻结再关联标签。固定组合按动量与抛压通道轮流选股，证券去重，预算 100，区间置信度使用 20 日移动区块 bootstrap。</p>
<h2>单路 Top100 标签效果</h2><table><thead><tr><th>路线</th><th>评价日</th><th>候选均值</th><th>Precision</th><th>Recall</th><th>Lift</th><th>rank_target 覆盖</th><th>候选超额收益</th></tr></thead><tbody>{single_html}</tbody></table>
<h2>动量固定预算增量</h2><table><thead><tr><th>组合</th><th>双方填满日</th><th>动量 Recall</th><th>组合 Recall</th><th>Delta Recall</th><th>净增命中</th><th>95% CI</th></tr></thead><tbody>{fixed_html}</tbody></table></main></html>"""


def evaluate_gate_experiments(
    run_root: Path,
    baseline_recall_dir: Path,
    dataset_root: Path,
    *,
    output_root: Path | None = None,
    budget: int = 100,
    block_length: int = DEFAULT_BLOCK_LENGTH,
    iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    seed: int = DEFAULT_RANDOM_SEED,
) -> Path:
    run_root = Path(run_root).resolve()
    baseline_recall_dir = Path(baseline_recall_dir).resolve()
    dataset_root = Path(dataset_root).resolve()
    experiment_root = run_root / "recall" / "candidate_experiments" / "gate_top100"
    recall_manifest_path = run_root / "recall" / "manifest.json"
    baseline_manifest_path = baseline_recall_dir / "manifest.json"
    recall_manifest = _read_json(recall_manifest_path)
    baseline_manifest = _read_json(baseline_manifest_path)
    dataset_manifest = _read_json(dataset_root / "manifest.json")
    if recall_manifest.get("stage") != "stage1" or recall_manifest.get("status") != "complete":
        raise ValueError("The new PIT run must contain a complete stage1 manifest")
    if baseline_manifest.get("stage") != "stage1" or baseline_manifest.get("status") != "complete":
        raise ValueError("The baseline momentum run must contain a complete stage1 manifest")
    if baseline_manifest.get("run_id") != BASELINE_RUN:
        raise ValueError(
            f"Expected momentum baseline {BASELINE_RUN}, found {baseline_manifest.get('run_id')}"
        )
    if dataset_manifest.get("dataset_version") != "v2":
        raise ValueError("Sell-pressure gate evaluation requires the shared v2 target dataset")
    aliases = dataset_manifest.get("symbol_aliases", {})
    run_configuration = recall_manifest.get("configuration", {})
    try:
        run_start = date.fromisoformat(run_configuration["start"])
        run_end = date.fromisoformat(run_configuration["end"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Research run manifest must declare its signal date range") from exc

    baseline_files = {
        path.stem: path
        for path in sorted((baseline_recall_dir / "holdings" / BASELINE_ROUTE).glob("*.csv"))
    }
    if not baseline_files:
        raise FileNotFoundError(f"No baseline momentum holdings at {baseline_recall_dir}")
    candidate_files: dict[str, dict[str, Path]] = {}
    for route in GATE_ORDER:
        route_dir = experiment_root / "holdings" / route
        files = {path.stem: path for path in sorted(route_dir.glob("*.csv"))}
        if files:
            candidate_files[route] = files
    required = {f"sell_pressure_G{i}" for i in range(9)}
    if not required.issubset(candidate_files):
        raise FileNotFoundError(
            f"Missing gate candidate routes: {sorted(required - set(candidate_files))}"
        )

    date_keys = {
        key
        for key in baseline_files
        if run_start <= date(int(key[:4]), int(key[4:6]), int(key[6:8])) <= run_end
    }
    expected_dates = {
        row["signal_date"].replace("-", "")
        for row in _read_csv(dataset_root / "daily_summary.csv")
        if run_start <= date.fromisoformat(row["signal_date"]) <= run_end
    }
    if not date_keys:
        raise ValueError("No baseline holdings overlap the research run date range")
    missing_baseline = expected_dates - date_keys
    if missing_baseline:
        raise ValueError(
            f"Baseline holdings are missing {len(missing_baseline)} dates in the research range"
        )
    targets_by_day, valid_days, target_counts, label_hashes = _load_daily_targets(
        dataset_root, dataset_manifest, date_keys
    )
    relevant_days = sorted(
        f"{key[:4]}-{key[4:6]}-{key[6:8]}"
        for key in date_keys
        if valid_days.get(f"{key[:4]}-{key[4:6]}-{key[6:8]}", 0) > 0
    )
    if not relevant_days:
        raise ValueError("Baseline has no dates with mature, valid v2 labels")

    baseline_by_day = {}
    baseline_hashes = {}
    for key, path in baseline_files.items():
        relative = f"holdings/{BASELINE_ROUTE}/{path.name}"
        baseline_hashes[relative] = _manifest_file_hash(
            baseline_manifest, relative, baseline_recall_dir
        )
        baseline_by_day[key] = _read_ranked(path, aliases, budget)

    candidates_by_route_day = {}
    candidate_hashes = {}
    for route, files in candidate_files.items():
        for key, path in files.items():
            relative = f"candidate_experiments/gate_top100/holdings/{route}/{path.name}"
            candidate_hashes[relative] = _manifest_file_hash(
                recall_manifest, relative, run_root / "recall"
            )
            candidates_by_route_day[(route, key)] = _read_ranked(path, aliases, budget)

    single_rows = []
    single_summaries = []
    fixed_daily = []
    fixed_summaries = []
    annual_rows = []
    base_keys = sorted(date_keys)
    scenario_routes: list[tuple[str, ...]] = []
    scenario_routes.extend((f"sell_pressure_G{i}",) for i in range(9))
    scenario_routes.extend((route,) for route in GATE_ORDER[9:] if route in candidate_files)
    scenario_routes.extend(
        [
            ("sell_pressure_decay_G9", "sell_pressure_absorption_G9"),
            ("sell_pressure_decay_G11", "sell_pressure_absorption_G11"),
        ]
    )

    keys_by_month: dict[str, list[str]] = defaultdict(list)
    for key in base_keys:
        keys_by_month[key[:6]].append(key)
    for month, month_keys in sorted(keys_by_month.items()):
        days_in_month = {f"{key[:4]}-{key[4:6]}-{key[6:8]}" for key in month_keys}
        labels_by_day = _read_label_days(dataset_root / "labels" / f"{month}.csv", days_in_month)
        for key in month_keys:
            signal_day = f"{key[:4]}-{key[4:6]}-{key[6:8]}"
            labels = labels_by_day.get(signal_day, [])
            for route in candidate_files:
                rows = [
                    {"symbol": symbol, "rank": str(rank), "side": "long"}
                    for rank, symbol in enumerate(
                        candidates_by_route_day.get((route, key), []), start=1
                    )
                ]
                single_rows.append(
                    _evaluate_day("recall", route, signal_day, labels, rows, aliases=aliases)
                )

            if valid_days.get(signal_day, 0) <= 0:
                continue
            for added_routes in scenario_routes:
                if any(route not in candidate_files for route in added_routes):
                    continue
                comparison = "momentum_plus_" + "_and_".join(added_routes)
                routes = {BASELINE_ROUTE: baseline_by_day[key]}
                for route in added_routes:
                    routes[route] = candidates_by_route_day.get((route, key), [])
                master_routes = tuple(sorted(routes))
                fixed_daily.append(
                    _fixed_row(
                        comparison,
                        "momentum_vs_sell_pressure",
                        budget,
                        signal_day,
                        routes,
                        targets_by_day.get(signal_day, set()),
                        target_counts.get(signal_day, 0),
                        master_routes,
                        (BASELINE_ROUTE,),
                        added_routes,
                    )
                )

    for route in candidate_files:
        single_summaries.append(
            _single_summary([row for row in single_rows if row["strategy"] == route], route)
        )
        for year in ("2021", "2022", "2023", "2024", "2025"):
            year_rows = [
                row
                for row in single_rows
                if row["strategy"] == route and row["signal_date"].startswith(year)
            ]
            single_summaries.append(_single_summary(year_rows, route, year))

    for added_routes in scenario_routes:
        if any(route not in candidate_files for route in added_routes):
            continue
        comparison = "momentum_plus_" + "_and_".join(added_routes)
        scenario_rows = [row for row in fixed_daily if row["comparison"] == comparison]
        fixed_summaries.append(
            _fixed_summary(comparison, scenario_rows, block_length, iterations, seed)
        )
        for year in ("2021", "2022", "2023", "2024", "2025"):
            rows = [row for row in scenario_rows if row["signal_date"].startswith(year)]
            full = [
                row
                for row in rows
                if row["baseline_fill_rate"] >= 1 and row["augmented_fill_rate"] >= 1
            ]
            interval = block_bootstrap_mean_interval(
                [float(row["delta_recall"]) for row in full],
                block_length=block_length,
                iterations=iterations,
                seed=seed,
            )
            annual_rows.append(
                {
                    "comparison": comparison,
                    "year": year,
                    "paired_days": len(rows),
                    "both_fill_100_days": len(full),
                    "baseline_recall_mean": _mean(full, "baseline_recall"),
                    "augmented_recall_mean": _mean(full, "augmented_recall"),
                    "delta_recall_mean": interval["mean"],
                    "net_hits": sum(int(row["net_target_hits"]) for row in full),
                }
            )

    code_hash = sha256_file(Path(__file__))
    input_hash_payload = {
        "run_manifest": sha256_file(recall_manifest_path),
        "baseline_manifest": sha256_file(baseline_manifest_path),
        "dataset_manifest": sha256_file(dataset_root / "manifest.json"),
        "code": code_hash,
        "budget": budget,
        "block_length": block_length,
        "iterations": iterations,
        "seed": seed,
        "scenarios": scenario_routes,
    }
    evaluation_id = hashlib.sha256(
        json.dumps(input_hash_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    base_output = Path(output_root or run_root / "evaluations" / "gate_p0").resolve()
    base_output = evaluation_output_root(run_root / "recall", dataset_root, base_output)
    destination = base_output / evaluation_id
    if destination.exists():
        raise FileExistsError(f"Gate evaluation already exists: {destination}")
    base_output.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{evaluation_id}.building-", dir=str(base_output)))
    try:
        single_fields = [
            "strategy",
            "year",
            "evaluated_days",
            "not_evaluated_days",
            "candidate_count_mean",
            "precision_mean",
            "recall_mean",
            "lift_mean",
            "rank_target_coverage_mean",
            "candidate_return_5d_mean",
            "universe_return_5d_mean",
            "candidate_return_excess_5d_mean",
            "micro_precision",
            "micro_recall",
            "micro_lift",
        ]
        fixed_fields = list(fixed_summaries[0]) if fixed_summaries else []
        annual_fields = list(annual_rows[0]) if annual_rows else []
        write_csv(temporary / "single_route_daily.csv", SINGLE_FIELDS, single_rows)
        write_csv(temporary / "single_route_summary.csv", single_fields, single_summaries)
        write_csv(temporary / "fixed_budget_daily.csv", INCREMENTAL_FIELDS, fixed_daily)
        write_csv(temporary / "fixed_budget_summary.csv", fixed_fields, fixed_summaries)
        write_csv(temporary / "annual_stability.csv", annual_fields, annual_rows)
        (temporary / "report.html").write_text(
            _report_html(single_summaries, fixed_summaries, recall_manifest["run_id"]),
            encoding="utf-8",
        )
        output_hashes = {
            path.name: sha256_file(path) for path in sorted(temporary.iterdir()) if path.is_file()
        }
        manifest = {
            "schema_version": 1,
            "evaluation_id": evaluation_id,
            "status": "complete",
            "run_id": recall_manifest["run_id"],
            "baseline_run_id": baseline_manifest.get("run_id"),
            "dataset_version": dataset_manifest.get("dataset_version"),
            "dataset_manifest_sha256": input_hash_payload["dataset_manifest"],
            "recall_manifest_sha256": input_hash_payload["run_manifest"],
            "baseline_manifest_sha256": input_hash_payload["baseline_manifest"],
            "code_sha256": code_hash,
            "budget": budget,
            "candidate_selection": "Top 100 per route by score rank, stable symbol tie-break, existing route candidate lists remain unchanged",
            "merge_rule": "round robin by ascending route name, stable rank, deduplicate by point-in-time security alias",
            "bootstrap": {
                "method": "moving block percentile interval",
                "block_length": block_length,
                "iterations": iterations,
                "seed": seed,
            },
            "continuous_e_l": "G2 score D=1-L/E without E>=1.5 and L<1 hard gates; this is monotonic in E/L",
            "label_access": "only after candidate files were generated and fingerprinted",
            "candidate_input_hashes": candidate_hashes,
            "baseline_input_hashes": baseline_hashes,
            "label_hashes": label_hashes,
            "outputs": output_hashes,
        }
        write_json(temporary / "manifest.json", manifest)
        os.replace(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--baseline-recall-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--block-length", type=int, default=DEFAULT_BLOCK_LENGTH)
    parser.add_argument("--iterations", type=int, default=DEFAULT_BOOTSTRAP_ITERATIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    args = parser.parse_args(argv)
    result = evaluate_gate_experiments(
        args.run_root,
        args.baseline_recall_dir,
        args.dataset_root,
        output_root=args.output_root,
        budget=args.budget,
        block_length=args.block_length,
        iterations=args.iterations,
        seed=args.seed,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
