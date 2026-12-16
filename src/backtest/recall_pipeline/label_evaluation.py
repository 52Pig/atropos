"""Evaluate recall and ranking outputs against shared future-return labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import shutil
import uuid
from collections import defaultdict
from pathlib import Path

from backtest.application.performance import (
    annual_return,
    annual_volatility,
    max_drawdown,
    sharpe_ratio,
)

from .storage import evaluation_output_root, sha256_file, write_json


SUMMARY_FIELDS = [
    "stage",
    "strategy",
    "version",
    "run_id",
    "top_n",
    "evaluated_days",
    "not_matured_days",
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
    "backtest_annual_return",
    "backtest_total_return",
    "backtest_max_drawdown",
    "backtest_sharpe",
    "benchmark_total_return",
    "benchmark_annual_return",
    "benchmark_max_drawdown",
    "benchmark_annual_volatility",
    "benchmark_sharpe",
]
DAILY_FIELDS = [
    "stage",
    "strategy",
    "signal_date",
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


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: list[float]):
    return sum(values) / len(values) if values else None


def _benchmark_stats(nav_path: Path) -> dict:
    rows = _read_csv(nav_path)
    values = [float(row["benchmark_nav"]) for row in rows if row.get("benchmark_nav")]
    if not values:
        return {}
    daily_returns = [values[index] / values[index - 1] - 1.0 for index in range(1, len(values))]
    drawdown, _, _ = max_drawdown(values)
    return {
        "total_return": values[-1] / values[0] - 1.0,
        "annual_return": annual_return(daily_returns),
        "max_drawdown": drawdown,
        "annual_volatility": annual_volatility(daily_returns),
        "sharpe_ratio": sharpe_ratio(daily_returns),
    }


def _candidate_rows(path: Path, top_n: int, *, ranking: bool) -> list[dict]:
    rows = _read_csv(path)
    if ranking:
        rows = [row for row in rows if row.get("selected", "").lower() == "true"]
    else:
        rows = [
            row for row in rows if row.get("side") == "long" and int(row.get("rank", 0)) <= top_n
        ]
    rows.sort(key=lambda row: (int(row.get("rank", 0)), row["symbol"]))
    unique = {}
    for row in rows:
        unique.setdefault(row["symbol"], row)
    return list(unique.values())


def _evaluate_day(stage, strategy, signal_date, labels, candidates, aliases=None):
    if aliases:
        labels = [dict(r, symbol=r["security_id"]) for r in labels]
        candidates = [
            {"symbol": s}
            for s in dict.fromkeys(aliases.get(r["symbol"], r["symbol"]) for r in candidates)
        ]
    valid_labels = {row["symbol"]: row for row in labels if row["label_status"] == "valid"}
    if not valid_labels:
        return {
            "stage": stage,
            "strategy": strategy,
            "signal_date": signal_date,
            "label_status": "not_matured"
            if any(row["label_status"] == "not_matured" for row in labels)
            else "no_valid_labels",
            "evaluation_universe_size": 0,
            "recall_target_count": 0,
            "rank_target_count": 0,
            "candidate_count": len(candidates),
            "evaluable_candidate_count": 0,
            "recall_target_hits": 0,
            "precision_recall_target": None,
            "recall_recall_target": None,
            "lift_recall_target": None,
            "rank_target_hits": 0,
            "rank_target_coverage": None,
            "candidate_return_5d_mean": None,
            "universe_return_5d_mean": None,
            "candidate_return_excess_5d_mean": None,
        }

    target_symbols = {
        symbol for symbol, row in valid_labels.items() if row["recall_target"].lower() == "true"
    }
    rank_symbols = {
        symbol for symbol, row in valid_labels.items() if row["rank_target"].lower() == "true"
    }
    candidate_symbols = [row["symbol"] for row in candidates]
    evaluable_candidates = [symbol for symbol in candidate_symbols if symbol in valid_labels]
    target_hits = sum(symbol in target_symbols for symbol in evaluable_candidates)
    rank_hits = sum(symbol in rank_symbols for symbol in evaluable_candidates)
    universe_size = len(valid_labels)
    target_count = len(target_symbols)
    candidate_count = len(evaluable_candidates)
    precision = target_hits / candidate_count if candidate_count else None
    recall = target_hits / target_count if target_count else None
    baseline_rate = target_count / universe_size if universe_size else None
    lift = precision / baseline_rate if precision is not None and baseline_rate else None
    rank_coverage = rank_hits / len(rank_symbols) if rank_symbols else None
    candidate_returns = [
        float(valid_labels[symbol]["forward_return_5d"])
        for symbol in evaluable_candidates
        if valid_labels[symbol]["forward_return_5d"]
    ]
    universe_returns = [
        float(row["forward_return_5d"]) for row in valid_labels.values() if row["forward_return_5d"]
    ]
    candidate_mean = _mean(candidate_returns)
    universe_mean = _mean(universe_returns)
    return {
        "stage": stage,
        "strategy": strategy,
        "signal_date": signal_date,
        "label_status": "valid",
        "evaluation_universe_size": universe_size,
        "recall_target_count": target_count,
        "rank_target_count": len(rank_symbols),
        "candidate_count": len(candidates),
        "evaluable_candidate_count": candidate_count,
        "recall_target_hits": target_hits,
        "precision_recall_target": precision,
        "recall_recall_target": recall,
        "lift_recall_target": lift,
        "rank_target_hits": rank_hits,
        "rank_target_coverage": rank_coverage,
        "candidate_return_5d_mean": candidate_mean,
        "universe_return_5d_mean": universe_mean,
        "candidate_return_excess_5d_mean": (
            candidate_mean - universe_mean
            if candidate_mean is not None and universe_mean is not None
            else None
        ),
    }


def _summarize(daily_rows, *, stage, name, version, run_id, top_n, backtest):
    valid_days = [row for row in daily_rows if row["label_status"] == "valid"]
    total_hits = sum(row["recall_target_hits"] for row in valid_days)
    total_targets = sum(row["recall_target_count"] for row in valid_days)
    total_candidates = sum(row["evaluable_candidate_count"] for row in valid_days)
    total_universe = sum(row["evaluation_universe_size"] for row in valid_days)
    micro_precision = total_hits / total_candidates if total_candidates else None
    micro_recall = total_hits / total_targets if total_targets else None
    micro_baseline = total_targets / total_universe if total_universe else None
    stats = backtest.get("stats", {})
    benchmark = backtest.get("benchmark_stats", {})
    return {
        "stage": stage,
        "strategy": name,
        "version": version,
        "run_id": run_id,
        "top_n": top_n,
        "evaluated_days": len(valid_days),
        "not_matured_days": sum(row["label_status"] == "not_matured" for row in daily_rows),
        "candidate_count_mean": _mean([row["candidate_count"] for row in valid_days]),
        "precision_recall_target_mean": _mean(
            [
                row["precision_recall_target"]
                for row in valid_days
                if row["precision_recall_target"] is not None
            ]
        ),
        "recall_recall_target_mean": _mean(
            [
                row["recall_recall_target"]
                for row in valid_days
                if row["recall_recall_target"] is not None
            ]
        ),
        "lift_recall_target_mean": _mean(
            [
                row["lift_recall_target"]
                for row in valid_days
                if row["lift_recall_target"] is not None
            ]
        ),
        "rank_target_hits_mean": _mean([row["rank_target_hits"] for row in valid_days]),
        "rank_target_coverage_mean": _mean(
            [
                row["rank_target_coverage"]
                for row in valid_days
                if row["rank_target_coverage"] is not None
            ]
        ),
        "candidate_return_5d_mean": _mean(
            [
                row["candidate_return_5d_mean"]
                for row in valid_days
                if row["candidate_return_5d_mean"] is not None
            ]
        ),
        "universe_return_5d_mean": _mean(
            [
                row["universe_return_5d_mean"]
                for row in valid_days
                if row["universe_return_5d_mean"] is not None
            ]
        ),
        "candidate_return_excess_5d_mean": _mean(
            [
                row["candidate_return_excess_5d_mean"]
                for row in valid_days
                if row["candidate_return_excess_5d_mean"] is not None
            ]
        ),
        "micro_precision_recall_target": micro_precision,
        "micro_recall_recall_target": micro_recall,
        "micro_lift_recall_target": micro_precision / micro_baseline
        if micro_precision is not None and micro_baseline
        else None,
        "backtest_annual_return": stats.get("annual_return"),
        "backtest_total_return": stats.get("total_return"),
        "backtest_max_drawdown": stats.get("max_drawdown"),
        "backtest_sharpe": stats.get("sharpe_ratio"),
        "benchmark_total_return": backtest.get("benchmark_total_return"),
        "benchmark_annual_return": benchmark.get("annual_return"),
        "benchmark_max_drawdown": benchmark.get("max_drawdown"),
        "benchmark_annual_volatility": benchmark.get("annual_volatility"),
        "benchmark_sharpe": benchmark.get("sharpe_ratio"),
    }


def _html_report(rows, run_id, dataset_version):
    def percent(value):
        return "NA" if value is None else f"{float(value):.2%}"

    table_rows = []
    for row in rows:
        lift = row["lift_recall_target_mean"]
        coverage = row["rank_target_coverage_mean"]
        sharpe = row["backtest_sharpe"]
        table_rows.append(
            "<tr>"
            f"<td>{html.escape(row['stage'])}</td>"
            f"<td>{html.escape(row['strategy'])}</td>"
            f"<td>{row['evaluated_days']}</td>"
            f"<td>{percent(row['precision_recall_target_mean'])}</td>"
            f"<td>{percent(row['recall_recall_target_mean'])}</td>"
            f"<td>{'NA' if lift is None else format(lift, '.2f') + 'x'}</td>"
            f"<td>{'NA' if coverage is None else percent(coverage)}</td>"
            f"<td>{percent(row['candidate_return_excess_5d_mean'])}</td>"
            f"<td>{percent(row['backtest_annual_return'])}</td>"
            f"<td>{percent(row['backtest_max_drawdown'])}</td>"
            f"<td>{'NA' if sharpe is None else format(sharpe, '.2f')}</td>"
            f"<td>{percent(row['benchmark_annual_return'])}</td>"
            f"<td>{percent(row['benchmark_max_drawdown'])}</td>"
            f"<td>{percent(row['benchmark_annual_volatility'])}</td>"
            "</tr>"
        )
    return (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>策略标准标签评估</title>
<style>body{font:14px/1.5 Segoe UI,Microsoft YaHei,sans-serif;margin:32px;background:#f4f6f8;color:#17212b}main{max-width:1500px;margin:auto}table{border-collapse:collapse;background:white;width:100%;font-variant-numeric:tabular-nums}th,td{padding:10px;border-bottom:1px solid #d9e0e5;text-align:right}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}th{background:#edf1f3;color:#52616b}h1{font-size:22px}p{color:#52616b}</style>
<main><h1>召回与排序标准标签评估</h1>
<p>策略运行 __RUN__ · 评价标签版本 __VERSION__ · 按交易日等权汇总。__TARGET__</p>
<table><thead><tr><th>阶段</th><th>策略</th><th>有效天数</th><th>Precision</th><th>Recall</th><th>Lift</th><th>rank_target 覆盖</th><th>候选超额 5 日收益</th><th>回测年化</th><th>回测最大回撤</th><th>Sharpe</th><th>沪深300年化</th><th>沪深300最大回撤</th><th>沪深300年化波动</th></tr></thead><tbody>__ROWS__</tbody></table></main></html>""".replace(
            "__RUN__", html.escape(run_id)
        )
        .replace("__VERSION__", html.escape(dataset_version))
        .replace(
            "__TARGET__",
            "v2 以次日最高价至第 5 日收盘的复权收益严格超过 3% 且通过进出限制为达标。受阻计未命中，收益均值仅含可计算样本。"
            if dataset_version == "v2"
            else "召回目标为未来 5 日收益 &gt; 3%。",
        )
        .replace("__ROWS__", "".join(table_rows))
    )


def evaluate_outputs(
    recall_dir: Path,
    dataset_root: Path,
    *,
    rank_dir: Path | None = None,
    recall_top_n: int = 100,
    rank_top_n: int = 20,
    output_root: Path | None = None,
) -> Path:
    """Compare saved candidate outputs with the shared, future-only label set."""
    recall_dir = Path(recall_dir).resolve()
    dataset_root = Path(dataset_root).resolve()
    output_root = evaluation_output_root(recall_dir, dataset_root, output_root)
    rank_dir = Path(rank_dir).resolve() if rank_dir else None
    if recall_top_n <= 0 or rank_top_n <= 0:
        raise ValueError("top_n values must be positive")
    dataset_manifest = _read_json(dataset_root / "manifest.json")
    recall_manifest = _read_json(recall_dir / "manifest.json")
    if recall_manifest.get("stage") != "stage1":
        raise ValueError(f"Expected a stage1 recall directory: {recall_dir}")
    rank_manifest = _read_json(rank_dir / "manifest.json") if rank_dir else None
    if rank_manifest and rank_manifest.get("stage") != "stage2":
        raise ValueError(f"Expected a stage2 rank directory: {rank_dir}")

    catalog = _read_json(recall_dir / "factor_catalog.json")
    daily_summary = _read_csv(dataset_root / "daily_summary.csv")
    summary_by_month = defaultdict(list)
    for row in daily_summary:
        summary_by_month[row["signal_date"][:7].replace("-", "")].append(row)

    result_rows = []
    daily_result_rows = []
    for factor in catalog:
        factor_name = factor["name"]
        holdings_root = recall_dir / "holdings" / factor_name
        holding_files = {path.stem: path for path in sorted(holdings_root.glob("*.csv"))}
        factor_daily = []
        for month, dates in summary_by_month.items():
            if not any(day["signal_date"].replace("-", "") in holding_files for day in dates):
                continue
            label_path = dataset_root / "labels" / f"{month}.csv"
            labels_by_date = defaultdict(list)
            for label in _read_csv(label_path):
                labels_by_date[label["signal_date"]].append(label)
            for day in dates:
                key = day["signal_date"].replace("-", "")
                if key not in holding_files:
                    continue
                candidates = _candidate_rows(holding_files[key], recall_top_n, ranking=False)
                daily = _evaluate_day(
                    "recall",
                    factor_name,
                    day["signal_date"],
                    labels_by_date[day["signal_date"]],
                    candidates,
                    dataset_manifest.get("symbol_aliases"),
                )
                factor_daily.append(daily)
                daily_result_rows.append(daily)
        long_backtest = factor.get("backtests", {}).get("long", {}).get("summary", {})
        long_directory = factor.get("backtests", {}).get("long", {}).get("directory")
        if long_directory:
            long_backtest["benchmark_stats"] = _benchmark_stats(
                recall_dir / long_directory / long_backtest.get("nav_file", "nav.csv")
            )
        result_rows.append(
            _summarize(
                factor_daily,
                stage="recall",
                name=factor_name,
                version=factor.get("version") or "unversioned",
                run_id=recall_manifest["run_id"],
                top_n=recall_top_n,
                backtest=long_backtest,
            )
        )

    if rank_dir:
        rank_model = _read_json(rank_dir / "model.json")
        rank_model["backtest"]["benchmark_stats"] = _benchmark_stats(
            rank_dir / "backtest" / rank_model["backtest"].get("nav_file", "nav.csv")
        )
        prediction_root = rank_dir / "predictions"
        rank_files = {path.stem: path for path in sorted(prediction_root.glob("*.csv"))}
        rank_daily = []
        for month, dates in summary_by_month.items():
            if not any(day["signal_date"].replace("-", "") in rank_files for day in dates):
                continue
            labels_by_date = defaultdict(list)
            for label in _read_csv(dataset_root / "labels" / f"{month}.csv"):
                labels_by_date[label["signal_date"]].append(label)
            for day in dates:
                key = day["signal_date"].replace("-", "")
                if key not in rank_files:
                    continue
                candidates = _candidate_rows(rank_files[key], rank_top_n, ranking=True)
                daily = _evaluate_day(
                    "rank",
                    rank_model.get("model", {}).get("type", "ranker"),
                    day["signal_date"],
                    labels_by_date[day["signal_date"]],
                    candidates,
                    dataset_manifest.get("symbol_aliases"),
                )
                rank_daily.append(daily)
                daily_result_rows.append(daily)
        result_rows.append(
            _summarize(
                rank_daily,
                stage="rank",
                name=rank_model.get("model", {}).get("type", "ranker"),
                version=rank_model.get("model", {}).get("version", "unversioned"),
                run_id=rank_manifest["run_id"],
                top_n=rank_top_n,
                backtest=rank_model.get("backtest", {}),
            )
        )

    result_rows.sort(
        key=lambda row: (
            row["backtest_annual_return"] is None,
            -float(row["backtest_annual_return"] or 0),
            row["stage"],
            row["strategy"],
        )
    )
    id_payload = "|".join(
        [
            sha256_file(dataset_root / "manifest.json"),
            sha256_file(recall_dir / "manifest.json"),
            sha256_file(rank_dir / "manifest.json") if rank_dir else "",
            str(recall_top_n),
            str(rank_top_n),
        ]
    )
    evaluation_id = hashlib.sha256(id_payload.encode("utf-8")).hexdigest()[:16]
    result_dir = output_root / evaluation_id
    if result_dir.exists():
        raise FileExistsError(f"Evaluation output already exists: {result_dir}")
    temporary_dir = result_dir.with_name(f"{result_dir.name}.building-{uuid.uuid4().hex[:8]}")
    temporary_dir.mkdir(parents=True)
    try:
        summary_path = temporary_dir / "summary.csv"
        daily_path = temporary_dir / "daily_metrics.csv"
        report_path = temporary_dir / "report.html"
        _write_csv(summary_path, SUMMARY_FIELDS, result_rows)
        _write_csv(daily_path, DAILY_FIELDS, daily_result_rows)
        report_path.write_text(
            _html_report(
                result_rows, recall_manifest["run_id"], dataset_manifest["dataset_version"]
            ),
            encoding="utf-8",
        )
        outputs = {path.name: sha256_file(path) for path in (summary_path, daily_path, report_path)}
        manifest = {
            "schema_version": 1,
            "evaluation_id": evaluation_id,
            "dataset": str(dataset_root),
            "dataset_version": dataset_manifest["dataset_version"],
            "dataset_manifest_sha256": sha256_file(dataset_root / "manifest.json"),
            "recall_run_id": recall_manifest["run_id"],
            "recall_manifest_sha256": sha256_file(recall_dir / "manifest.json"),
            "rank_run_id": rank_manifest["run_id"] if rank_manifest else None,
            "rank_manifest_sha256": sha256_file(rank_dir / "manifest.json") if rank_dir else None,
            "recall_top_n": recall_top_n,
            "rank_top_n": rank_top_n,
            "target_definitions": dataset_manifest["target_definition"],
            "summary_rows": len(result_rows),
            "daily_rows": len(daily_result_rows),
            "outputs": outputs,
        }
        write_json(temporary_dir / "manifest.json", manifest)
        result_dir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary_dir, result_dir)
    except BaseException:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise
    return result_dir


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recall-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--rank-dir", type=Path)
    parser.add_argument("--recall-top-n", type=int, default=100)
    parser.add_argument("--rank-top-n", type=int, default=20)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args(argv)
    result = evaluate_outputs(
        args.recall_dir,
        args.dataset_root,
        rank_dir=args.rank_dir,
        recall_top_n=args.recall_top_n,
        rank_top_n=args.rank_top_n,
        output_root=args.output_root,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
