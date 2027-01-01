"""Evaluate intraday volatility routes under the configured candidate pool."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import shutil
import tempfile
from datetime import date
from pathlib import Path

from recall.combine import DEFAULT_MERGED_CAP

from .incremental_evaluation import (
    DEFAULT_BLOCK_LENGTH,
    DEFAULT_BOOTSTRAP_ITERATIONS,
    DEFAULT_RANDOM_SEED,
    _comparison_summary,
    _fixed_row,
    _load_daily_targets,
    _manifest_file_hash,
    _natural_row,
    block_bootstrap_mean_interval,
)
from .storage import evaluation_output_root, sha256_file, write_csv, write_json

BASELINE_ROUTE = "momentum_60_skip_1"
BASELINE_RUN_ID = "533d9028d4007fe665e7"
FEATURE_ROUTES = (
    "intraday_upside_volatility",
    "intraday_downside_volatility",
    "intraday_total_volatility",
    "intraday_early_decline",
    "g0_early_decline_control",
)
DEFAULT_BUDGETS = (100, 200, 300, 500, DEFAULT_MERGED_CAP)
COMPARISONS = tuple((f"momentum_plus_{route}", (route,)) for route in FEATURE_ROUTES) + (
    ("momentum_plus_all_intraday_routes", FEATURE_ROUTES),
)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_ranked(path: Path, aliases: dict[str, str], limit: int) -> list[str]:
    candidates = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("side") != "long" or int(row.get("rank", 0)) > limit:
                continue
            candidates.append((int(row["rank"]), aliases.get(row["symbol"], row["symbol"])))
    candidates.sort(key=lambda item: (item[0], item[1]))
    return list(dict.fromkeys(symbol for _, symbol in candidates))


def _candidate_union(routes: dict[str, list[str]], route_names: tuple[str, ...]) -> set[str]:
    return {symbol for route in route_names for symbol in routes.get(route, ())}


def _natural_summary(rows: list[dict], comparison: str, added_routes: tuple[str, ...]) -> dict:
    stats = _comparison_summary(
        rows,
        delta_field="incremental_recall",
        block_length=DEFAULT_BLOCK_LENGTH,
        bootstrap_iterations=DEFAULT_BOOTSTRAP_ITERATIONS,
        random_seed=DEFAULT_RANDOM_SEED,
    )
    return {
        "comparison": comparison,
        "added_routes": "|".join(added_routes),
        "paired_days": len(rows),
        "mean_baseline_candidates": _mean(rows, "baseline_candidate_count"),
        "mean_augmented_candidates": _mean(rows, "augmented_candidate_count"),
        "mean_unique_candidates_added": stats["mean_unique_candidates_added"],
        "mean_unique_target_hits_added": stats["mean_unique_target_hits_added"],
        "mean_incremental_recall": stats["mean"],
        "lower_95": stats["lower_95"],
        "upper_95": stats["upper_95"],
        "positive_day_fraction": stats["positive_day_fraction"],
        "mean_unique_precision": stats.get("mean_unique_precision"),
        "micro_unique_precision": stats.get("micro_unique_precision"),
        "mean_unique_lift": stats.get("mean_unique_lift"),
        "mean_baseline_precision": stats.get("mean_baseline_precision"),
        "mean_augmented_precision": stats.get("mean_augmented_precision"),
        "mean_baseline_recall": stats.get("mean_baseline_recall"),
        "mean_augmented_recall": stats.get("mean_augmented_recall"),
        "unique_evaluable_days": stats.get("unique_evaluable_days", 0),
    }


def _mean(rows: list[dict], field: str) -> float | None:
    values = [float(row[field]) for row in rows if row.get(field) is not None]
    return sum(values) / len(values) if values else None


def _fixed_summary(
    rows: list[dict], comparison: str, added_routes: tuple[str, ...], budget: int
) -> dict:
    stats = _comparison_summary(
        rows,
        delta_field="delta_recall",
        block_length=DEFAULT_BLOCK_LENGTH,
        bootstrap_iterations=DEFAULT_BOOTSTRAP_ITERATIONS,
        random_seed=DEFAULT_RANDOM_SEED + budget,
    )
    full_rows = [
        row
        for row in rows
        if row["baseline_fill_rate"] >= 1.0 and row["augmented_fill_rate"] >= 1.0
    ]
    return {
        "comparison": comparison,
        "added_routes": "|".join(added_routes),
        "budget": budget,
        "all_paired_days": len(rows),
        "both_fill_budget_days": stats["observations"],
        "underfilled_paired_days": len(rows) - stats["observations"],
        "crossed_cap_days": stats.get("crossed_cap_days", 0),
        "mean_truncated_candidates": stats.get("mean_truncated_count", 0.0),
        "mean_delta_recall_full_days": stats["mean"],
        "lower_95_full_days": stats["lower_95"],
        "upper_95_full_days": stats["upper_95"],
        "mean_delta_recall_all_days": stats["all_paired_mean"],
        "lower_95_all_days": stats["all_paired_lower_95"],
        "upper_95_all_days": stats["all_paired_upper_95"],
        "mean_net_target_hits_full_days": stats["mean_net_target_hits"],
        "mean_baseline_candidates": _mean(rows, "baseline_candidate_count"),
        "mean_augmented_candidates": _mean(rows, "augmented_candidate_count"),
        "mean_baseline_precision_full_days": _mean(full_rows, "baseline_precision"),
        "mean_augmented_precision_full_days": _mean(full_rows, "augmented_precision"),
        "mean_baseline_recall_full_days": _mean(full_rows, "baseline_recall"),
        "mean_augmented_recall_full_days": _mean(full_rows, "augmented_recall"),
        "mean_new_hits_full_days": _mean(full_rows, "new_hits"),
        "mean_displaced_hits_full_days": _mean(full_rows, "displaced_hits"),
        "mean_baseline_fill_rate": stats["mean_baseline_fill_rate"],
        "mean_augmented_fill_rate": stats["mean_augmented_fill_rate"],
    }


def _annual_rows(
    natural_by_comparison: dict[str, list[dict]],
    fixed_by_comparison: dict[tuple[str, int], list[dict]],
) -> list[dict]:
    results = []
    for year in ("2021", "2022", "2023", "2024", "2025"):
        for comparison, rows in natural_by_comparison.items():
            annual = [row for row in rows if row["signal_date"].startswith(year)]
            interval = block_bootstrap_mean_interval(
                [float(row["incremental_recall"]) for row in annual],
                block_length=DEFAULT_BLOCK_LENGTH,
                iterations=DEFAULT_BOOTSTRAP_ITERATIONS,
                seed=DEFAULT_RANDOM_SEED + int(year),
            )
            results.append(
                {
                    "comparison": comparison,
                    "added_routes": annual[0]["added_routes"] if annual else "",
                    "budget": "natural",
                    "year": year,
                    "paired_days": len(annual),
                    "both_fill_budget_days": len(annual),
                    "mean_delta_recall": interval["mean"],
                    "lower_95": interval["lower_95"],
                    "upper_95": interval["upper_95"],
                    "positive_day_fraction": (
                        sum(row["incremental_recall"] > 0 for row in annual) / len(annual)
                        if annual
                        else None
                    ),
                    "mean_net_target_hits": _mean(annual, "unique_target_hits_added"),
                }
            )
        for (comparison, budget), rows in fixed_by_comparison.items():
            annual = [row for row in rows if row["signal_date"].startswith(year)]
            full = [
                row
                for row in annual
                if row["baseline_fill_rate"] >= 1.0 and row["augmented_fill_rate"] >= 1.0
            ]
            interval = block_bootstrap_mean_interval(
                [float(row["delta_recall"]) for row in full],
                block_length=DEFAULT_BLOCK_LENGTH,
                iterations=DEFAULT_BOOTSTRAP_ITERATIONS,
                seed=DEFAULT_RANDOM_SEED + int(year) + budget,
            )
            results.append(
                {
                    "comparison": comparison,
                    "added_routes": annual[0]["added_routes"] if annual else "",
                    "budget": budget,
                    "year": year,
                    "paired_days": len(annual),
                    "both_fill_budget_days": len(full),
                    "mean_delta_recall": interval["mean"],
                    "lower_95": interval["lower_95"],
                    "upper_95": interval["upper_95"],
                    "positive_day_fraction": (
                        sum(row["delta_recall"] > 0 for row in full) / len(full) if full else None
                    ),
                    "mean_net_target_hits": _mean(full, "net_target_hits"),
                }
            )
    return results


def _rolling_rows(
    natural_by_comparison: dict[str, list[dict]],
    fixed_by_comparison: dict[tuple[str, int], list[dict]],
) -> list[dict]:
    results = []
    for comparison, rows in natural_by_comparison.items():
        ordered = sorted(rows, key=lambda row: row["signal_date"])
        for end_index in range(251, len(ordered)):
            if (
                end_index + 1 < len(ordered)
                and ordered[end_index]["signal_date"][:7]
                == ordered[end_index + 1]["signal_date"][:7]
            ):
                continue
            window = ordered[end_index - 251 : end_index + 1]
            interval = block_bootstrap_mean_interval(
                [float(row["incremental_recall"]) for row in window],
                block_length=DEFAULT_BLOCK_LENGTH,
                iterations=DEFAULT_BOOTSTRAP_ITERATIONS,
                seed=DEFAULT_RANDOM_SEED + int(window[-1]["signal_date"].replace("-", "")),
            )
            results.append(
                {
                    "comparison": comparison,
                    "added_routes": window[-1]["added_routes"],
                    "budget": "natural",
                    "window_start": window[0]["signal_date"],
                    "window_end": window[-1]["signal_date"],
                    "paired_days": len(window),
                    "both_fill_budget_days": len(window),
                    "mean_delta_recall_full_days": interval["mean"],
                    "lower_95_full_days": interval["lower_95"],
                    "upper_95_full_days": interval["upper_95"],
                    "positive_day_fraction_full_days": sum(
                        row["incremental_recall"] > 0 for row in window
                    )
                    / len(window),
                    "mean_delta_recall_all_days": interval["mean"],
                    "lower_95_all_days": interval["lower_95"],
                    "upper_95_all_days": interval["upper_95"],
                }
            )

    for (comparison, budget), rows in fixed_by_comparison.items():
        ordered = sorted(rows, key=lambda row: row["signal_date"])
        for end_index in range(251, len(ordered)):
            if (
                end_index + 1 < len(ordered)
                and ordered[end_index]["signal_date"][:7]
                == ordered[end_index + 1]["signal_date"][:7]
            ):
                continue
            window = ordered[end_index - 251 : end_index + 1]
            full = [
                row
                for row in window
                if row["baseline_fill_rate"] >= 1.0 and row["augmented_fill_rate"] >= 1.0
            ]
            end_seed = int(window[-1]["signal_date"].replace("-", "")) + budget
            all_interval = block_bootstrap_mean_interval(
                [float(row["delta_recall"]) for row in window],
                block_length=DEFAULT_BLOCK_LENGTH,
                iterations=DEFAULT_BOOTSTRAP_ITERATIONS,
                seed=DEFAULT_RANDOM_SEED + end_seed,
            )
            full_interval = block_bootstrap_mean_interval(
                [float(row["delta_recall"]) for row in full],
                block_length=DEFAULT_BLOCK_LENGTH,
                iterations=DEFAULT_BOOTSTRAP_ITERATIONS,
                seed=DEFAULT_RANDOM_SEED + end_seed,
            )
            results.append(
                {
                    "comparison": comparison,
                    "added_routes": window[-1]["added_routes"],
                    "budget": budget,
                    "window_start": window[0]["signal_date"],
                    "window_end": window[-1]["signal_date"],
                    "paired_days": len(window),
                    "both_fill_budget_days": len(full),
                    "mean_delta_recall_full_days": full_interval["mean"],
                    "lower_95_full_days": full_interval["lower_95"],
                    "upper_95_full_days": full_interval["upper_95"],
                    "positive_day_fraction_full_days": (
                        sum(row["delta_recall"] > 0 for row in full) / len(full) if full else None
                    ),
                    "mean_delta_recall_all_days": all_interval["mean"],
                    "lower_95_all_days": all_interval["lower_95"],
                    "upper_95_all_days": all_interval["upper_95"],
                }
            )
    return results


def _render_report(
    run_id: str,
    natural_summary: list[dict],
    fixed_summary: list[dict],
    annual_rows: list[dict],
    rolling_rows: list[dict],
) -> str:
    def percent(value) -> str:
        return "NA" if value is None else f"{float(value):.2%}"

    def points(value) -> str:
        return "NA" if value is None else f"{float(value) * 100:.2f} pp"

    def number(value, digits: int = 2) -> str:
        return "NA" if value is None else f"{float(value):,.{digits}f}"

    natural_table = "".join(
        "<tr>"
        f"<td>{html.escape(row['comparison'])}</td>"
        f"<td>{number(row['mean_augmented_candidates'])}</td>"
        f"<td>{number(row['mean_unique_candidates_added'])}</td>"
        f"<td>{number(row['mean_unique_target_hits_added'])}</td>"
        f"<td>{percent(row['mean_unique_precision'])}</td>"
        f"<td>{number(row['mean_unique_lift'])}</td>"
        f"<td>{points(row['mean_incremental_recall'])}</td>"
        f"<td>[{points(row['lower_95'])}, {points(row['upper_95'])}]</td>"
        f"<td>{percent(row['mean_baseline_precision'])}</td>"
        f"<td>{percent(row['mean_baseline_recall'])}</td>"
        f"<td>{percent(row['mean_augmented_precision'])}</td>"
        f"<td>{percent(row['mean_augmented_recall'])}</td>"
        "</tr>"
        for row in natural_summary
    )
    fixed_table = "".join(
        "<tr>"
        f"<td>{html.escape(row['comparison'])}</td>"
        f"<td>{row['budget']}</td>"
        f"<td>{row['both_fill_budget_days']} / {row['all_paired_days']}</td>"
        f"<td>{percent(row['mean_baseline_fill_rate'])}</td>"
        f"<td>{percent(row['mean_augmented_fill_rate'])}</td>"
        f"<td>{number(row['crossed_cap_days'], 0)}</td>"
        f"<td>{number(row['mean_truncated_candidates'])}</td>"
        f"<td>{number(row['mean_net_target_hits_full_days'])}</td>"
        f"<td>{number(row['mean_new_hits_full_days'])}</td>"
        f"<td>{number(row['mean_displaced_hits_full_days'])}</td>"
        f"<td>{percent(row['mean_baseline_precision_full_days'])}</td>"
        f"<td>{percent(row['mean_augmented_precision_full_days'])}</td>"
        f"<td>{percent(row['mean_baseline_recall_full_days'])}</td>"
        f"<td>{percent(row['mean_augmented_recall_full_days'])}</td>"
        f"<td>{points(row['mean_delta_recall_full_days'])}</td>"
        f"<td>[{points(row['lower_95_full_days'])}, {points(row['upper_95_full_days'])}]</td>"
        f"<td>{points(row['mean_delta_recall_all_days'])}</td>"
        f"<td>[{points(row['lower_95_all_days'])}, {points(row['upper_95_all_days'])}]</td>"
        "</tr>"
        for row in fixed_summary
    )
    annual_table = "".join(
        "<tr>"
        f"<td>{html.escape(row['comparison'])}</td>"
        f"<td>{html.escape(str(row['budget']))}</td>"
        f"<td>{row['year']}</td>"
        f"<td>{row['both_fill_budget_days']} / {row['paired_days']}</td>"
        f"<td>{points(row['mean_delta_recall'])}</td>"
        f"<td>[{points(row['lower_95'])}, {points(row['upper_95'])}]</td>"
        f"<td>{percent(row['positive_day_fraction'])}</td>"
        "</tr>"
        for row in annual_rows
    )
    rolling_worst = {}
    for row in rolling_rows:
        key = (row["comparison"], str(row["budget"]))
        use_full = row["mean_delta_recall_full_days"] is not None
        value = (
            row["mean_delta_recall_full_days"] if use_full else row["mean_delta_recall_all_days"]
        )
        current = rolling_worst.get(key)
        if current is None or value < current["value"]:
            rolling_worst[key] = {"row": row, "value": value, "use_full": use_full}
    rolling_table = "".join(
        "<tr>"
        f"<td>{html.escape(comparison)}</td>"
        f"<td>{html.escape(budget)}</td>"
        f"<td>{item['row']['window_start']} 至 {item['row']['window_end']}</td>"
        f"<td>{'双方满额日' if item['use_full'] else '全部配对日，预算未满'}</td>"
        f"<td>{points(item['value'])}</td>"
        f"<td>[{points(item['row']['lower_95_full_days'] if item['use_full'] else item['row']['lower_95_all_days'])}, "
        f"{points(item['row']['upper_95_full_days'] if item['use_full'] else item['row']['upper_95_all_days'])}]</td>"
        f"<td>{item['row']['both_fill_budget_days']} / {item['row']['paired_days']}</td>"
        "</tr>"
        for (comparison, budget), item in sorted(rolling_worst.items())
    )
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>日内波动率多路召回池评估</title>
<style>body{{font:14px/1.55 Segoe UI,Microsoft YaHei,sans-serif;margin:28px;background:#f4f6f8;color:#17212b}}main{{max-width:1500px;margin:auto}}table{{border-collapse:collapse;background:white;width:100%;font-variant-numeric:tabular-nums;margin:12px 0 28px}}th,td{{padding:8px;border-bottom:1px solid #d9e0e5;text-align:right;white-space:nowrap}}th{{background:#edf1f3;position:sticky;top:0}}td:first-child,th:first-child{{text-align:left}}h1{{font-size:22px}}.note{{max-width:1100px;color:#42515b}}</style>
<main><h1>日内波动率多路召回池评估</h1>
<p>Run {html.escape(run_id)} · 标签 v2 · 动量基线 · 单路最多 100 · 总池上限 {DEFAULT_MERGED_CAP} · 20 日区块 bootstrap，2,000 次</p>
<p class="note">自然扩容表统计动量基线加入新通道后的并集与独有候选。固定预算表按名次、通道名称升序轮询去重并截断。固定预算置信区间主结果只统计双方填满预算的日子，全部配对日结果单列。动量基线只有 100 只，预算高于 100 时基线通常未满，不能将全部配对日的差值解释为等额替换效果。</p>
<h2>自然扩容</h2><table><thead><tr><th>加入通道</th><th>并集日均候选</th><th>日均独有候选</th><th>日均新增命中</th><th>独有 Precision</th><th>独有 Lift</th><th>增量 Recall（百分点）</th><th>95% 区间（百分点）</th><th>基线 Precision</th><th>基线 Recall</th><th>并集 Precision</th><th>并集 Recall</th></tr></thead><tbody>{natural_table}</tbody></table>
<h2>固定预算截断池</h2><table><thead><tr><th>加入通道</th><th>预算</th><th>双方满额 / 配对日</th><th>基线填充</th><th>实验填充</th><th>超过预算天数</th><th>日均截断数</th><th>净增命中</th><th>新进命中</th><th>挤出命中</th><th>基线 Precision</th><th>实验 Precision</th><th>基线 Recall</th><th>实验 Recall</th><th>ΔRecall（百分点，双方满额）</th><th>满额日 95% 区间（百分点）</th><th>全部配对日 ΔRecall（百分点）</th><th>全部配对日 95% 区间（百分点）</th></tr></thead><tbody>{fixed_table}</tbody></table>
<h2>年度稳定性</h2><table><thead><tr><th>加入通道</th><th>预算</th><th>年份</th><th>双方满额 / 配对日</th><th>ΔRecall（百分点）</th><th>95% 区间（百分点）</th><th>正增量日比例</th></tr></thead><tbody>{annual_table}</tbody></table>
<h2>最差滚动 252 交易日窗口</h2><table><thead><tr><th>加入通道</th><th>预算</th><th>窗口</th><th>统计口径</th><th>ΔRecall（百分点）</th><th>95% 区间（百分点）</th><th>双方满额 / 配对日</th></tr></thead><tbody>{rolling_table}</tbody></table>
<p><a href="natural_expansion_daily.csv">自然扩容逐日数据</a> · <a href="fixed_budget_daily.csv">固定预算逐日数据</a> · <a href="annual_stability.csv">年度明细</a> · <a href="rolling_stability.csv">滚动窗口明细</a></p>
</main></html>"""


def evaluate_intraday_volatility_incremental(
    run_root: Path,
    baseline_recall_dir: Path,
    dataset_root: Path,
    *,
    output_root: Path | None = None,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
) -> Path:
    run_root = Path(run_root).resolve()
    baseline_recall_dir = Path(baseline_recall_dir).resolve()
    dataset_root = Path(dataset_root).resolve()
    recall_dir = run_root / "recall"
    research_manifest_path = recall_dir / "manifest.json"
    baseline_manifest_path = baseline_recall_dir / "manifest.json"
    dataset_manifest_path = dataset_root / "manifest.json"
    research_manifest = _read_json(research_manifest_path)
    baseline_manifest = _read_json(baseline_manifest_path)
    dataset_manifest = _read_json(dataset_manifest_path)
    if research_manifest.get("stage") != "stage1" or research_manifest.get("status") != "complete":
        raise ValueError("Intraday volatility run must have a complete stage1 manifest")
    if baseline_manifest.get("run_id") != BASELINE_RUN_ID:
        raise ValueError(f"Expected momentum baseline {BASELINE_RUN_ID}")
    if baseline_manifest.get("stage") != "stage1" or baseline_manifest.get("status") != "complete":
        raise ValueError("The momentum baseline must have a complete stage1 manifest")
    if dataset_manifest.get("dataset_version") != "v2":
        raise ValueError("Intraday volatility research requires the shared v2 target dataset")
    if not budgets or any(budget <= 0 or budget > DEFAULT_MERGED_CAP for budget in budgets):
        raise ValueError(f"Budgets must be within 1..{DEFAULT_MERGED_CAP}")
    budgets = tuple(sorted(set(budgets)))

    config = research_manifest.get("configuration", {})
    start_day, end_day = date.fromisoformat(config["start"]), date.fromisoformat(config["end"])
    baseline_root = baseline_recall_dir / "holdings" / BASELINE_ROUTE
    baseline_files = {
        path.stem: path
        for path in sorted(baseline_root.glob("*.csv"))
        if start_day
        <= date.fromisoformat(f"{path.stem[:4]}-{path.stem[4:6]}-{path.stem[6:8]}")
        <= end_day
    }
    if not baseline_files:
        raise FileNotFoundError("No baseline holdings overlap the research date range")
    date_keys = set(baseline_files)
    valid_symbols: dict[str, set[str]] = {}
    targets_by_day, valid_days, target_counts, label_hashes = _load_daily_targets(
        dataset_root, dataset_manifest, date_keys, valid_symbols=valid_symbols
    )
    aliases = dataset_manifest.get("symbol_aliases", {})

    baseline_by_day = {}
    baseline_hashes = {}
    for key, path in baseline_files.items():
        relative = f"holdings/{BASELINE_ROUTE}/{path.name}"
        baseline_hashes[relative] = _manifest_file_hash(
            baseline_manifest, relative, baseline_recall_dir
        )
        baseline_by_day[key] = _read_ranked(path, aliases, 100)

    recall_root = recall_dir / "candidate_experiments" / "fixed_top100" / "holdings"
    candidate_by_route_day: dict[str, dict[str, list[str]]] = {}
    candidate_hashes = {}
    for route in FEATURE_ROUTES:
        candidate_by_route_day[route] = {}
        for key in sorted(date_keys):
            path = recall_root / route / f"{key}.csv"
            relative = f"candidate_experiments/fixed_top100/holdings/{route}/{path.name}"
            candidate_hashes[relative] = _manifest_file_hash(
                research_manifest, relative, recall_dir
            )
            candidate_by_route_day[route][key] = _read_ranked(path, aliases, 100)

    natural_daily = []
    natural_summary = []
    fixed_daily = []
    fixed_summary = []
    natural_by_comparison = {}
    fixed_by_comparison = {}
    for comparison, added_routes in COMPARISONS:
        natural_rows = []
        fixed_rows_by_budget = {budget: [] for budget in budgets}
        for key in sorted(date_keys):
            signal_day = f"{key[:4]}-{key[4:6]}-{key[6:8]}"
            if valid_days.get(signal_day, 0) <= 0:
                continue
            route_candidates = {BASELINE_ROUTE: baseline_by_day[key]}
            route_candidates.update(
                {route: candidate_by_route_day[route][key] for route in FEATURE_ROUTES}
            )
            targets = targets_by_day.get(signal_day, set())
            valid = valid_symbols.get(signal_day, set())
            natural = _natural_row(
                comparison,
                "momentum_baseline",
                signal_day,
                route_candidates,
                targets,
                target_counts.get(signal_day, 0),
                (BASELINE_ROUTE,),
                added_routes,
                valid,
            )
            natural_daily.append(natural)
            natural_rows.append(natural)
            merged_routes = (BASELINE_ROUTE, *added_routes)
            uncapped_count = len(_candidate_union(route_candidates, merged_routes))
            for budget in budgets:
                fixed = _fixed_row(
                    comparison,
                    "momentum_baseline",
                    budget,
                    signal_day,
                    route_candidates,
                    targets,
                    target_counts.get(signal_day, 0),
                    tuple(sorted(merged_routes)),
                    (BASELINE_ROUTE,),
                    added_routes,
                    valid,
                )
                fixed["truncated_count"] = max(uncapped_count - budget, 0)
                fixed["crossed_cap"] = int(uncapped_count > budget)
                fixed_daily.append(fixed)
                fixed_rows_by_budget[budget].append(fixed)

        natural_by_comparison[comparison] = natural_rows
        natural_summary.append(_natural_summary(natural_rows, comparison, added_routes))
        for budget, rows in fixed_rows_by_budget.items():
            fixed_by_comparison[(comparison, budget)] = rows
            fixed_summary.append(_fixed_summary(rows, comparison, added_routes, budget))

    annual_rows = _annual_rows(natural_by_comparison, fixed_by_comparison)
    rolling_rows = _rolling_rows(natural_by_comparison, fixed_by_comparison)
    output_base = Path(output_root or run_root / "evaluations" / "multiroute_pool_v2").resolve()
    output_base = evaluation_output_root(recall_dir, dataset_root, output_base)
    code_paths = (
        Path(__file__),
        Path(__file__).with_name("incremental_evaluation.py"),
    )
    input_identity = {
        "research_manifest": sha256_file(research_manifest_path),
        "baseline_manifest": sha256_file(baseline_manifest_path),
        "dataset_manifest": sha256_file(dataset_manifest_path),
        "code": {path.name: sha256_file(path) for path in code_paths},
        "budgets": budgets,
        "comparisons": COMPARISONS,
        "block_length": DEFAULT_BLOCK_LENGTH,
        "bootstrap_iterations": DEFAULT_BOOTSTRAP_ITERATIONS,
        "random_seed": DEFAULT_RANDOM_SEED,
    }
    evaluation_id = hashlib.sha256(
        json.dumps(input_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    destination = output_base / evaluation_id
    if destination.exists():
        raise FileExistsError(f"Multiroute-pool evaluation already exists: {destination}")
    output_base.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{evaluation_id}.building-", dir=output_base))
    try:
        write_csv(temporary / "natural_expansion_daily.csv", list(natural_daily[0]), natural_daily)
        write_csv(
            temporary / "natural_expansion_summary.csv",
            list(natural_summary[0]),
            natural_summary,
        )
        write_csv(temporary / "fixed_budget_daily.csv", list(fixed_daily[0]), fixed_daily)
        write_csv(temporary / "fixed_budget_summary.csv", list(fixed_summary[0]), fixed_summary)
        write_csv(temporary / "annual_stability.csv", list(annual_rows[0]), annual_rows)
        write_csv(temporary / "rolling_stability.csv", list(rolling_rows[0]), rolling_rows)
        (temporary / "report.html").write_text(
            _render_report(
                research_manifest["run_id"],
                natural_summary,
                fixed_summary,
                annual_rows,
                rolling_rows,
            ),
            encoding="utf-8",
        )
        output_hashes = {
            path.name: sha256_file(path) for path in sorted(temporary.iterdir()) if path.is_file()
        }
        write_json(
            temporary / "manifest.json",
            {
                "schema_version": 1,
                "evaluation_version": "intraday_volatility_multiroute_pool_v2",
                "evaluation_id": evaluation_id,
                "status": "complete",
                "run_id": research_manifest["run_id"],
                "baseline_run_id": baseline_manifest["run_id"],
                "dataset_version": dataset_manifest["dataset_version"],
                "budgets": budgets,
                "maximum_pool_size": DEFAULT_MERGED_CAP,
                "route_candidate_limit": 100,
                "merge_rule": "ascending route name, then rank, deduplicate by point-in-time security alias",
                "natural_expansion": "full union before the merged-pool cap",
                "bootstrap": {
                    "method": "20-session moving-block percentile interval",
                    "block_length": DEFAULT_BLOCK_LENGTH,
                    "iterations": DEFAULT_BOOTSTRAP_ITERATIONS,
                    "seed": DEFAULT_RANDOM_SEED,
                },
                "candidate_input_hashes": candidate_hashes,
                "baseline_input_hashes": baseline_hashes,
                "label_hashes": label_hashes,
                "outputs": output_hashes,
            },
        )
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
    parser.add_argument("--budgets", type=int, nargs="+", default=DEFAULT_BUDGETS)
    args = parser.parse_args(argv)
    result = evaluate_intraday_volatility_incremental(
        args.run_root,
        args.baseline_recall_dir,
        args.dataset_root,
        budgets=tuple(args.budgets),
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
