"""Compute B=500 multi-route quality metrics from frozen recall outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _max_drawdown(returns: list[float]) -> float:
    value = peak = 1.0
    drawdown = 0.0
    for daily_return in returns:
        value *= 1.0 + daily_return
        peak = max(peak, value)
        drawdown = min(drawdown, value / peak - 1.0)
    return drawdown


def _metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"evaluated_days": 0}
    precision = [row["precision"] for row in rows if row["precision"] is not None]
    recall = [row["recall"] for row in rows]
    f1 = [row["f1"] for row in rows]
    returns = [row["mean_return_5d"] for row in rows if row["mean_return_5d"] is not None]
    hits = sum(row["hits"] for row in rows)
    candidates = sum(row["candidates"] for row in rows)
    targets = sum(row["targets"] for row in rows)
    value = 1.0
    for daily_return in returns:
        value *= 1.0 + daily_return
    return {
        "evaluated_days": len(rows),
        "mean_candidates": sum(row["candidates"] for row in rows) / len(rows),
        "mean_precision": sum(precision) / len(precision) if precision else None,
        "mean_recall": sum(recall) / len(rows),
        "mean_f1": sum(f1) / len(rows),
        "micro_precision": hits / candidates if candidates else None,
        "micro_recall": hits / targets if targets else None,
        "mean_return_5d": sum(returns) / len(returns) if returns else None,
        "median_return_5d": sorted(returns)[len(returns) // 2] if returns else None,
        "cumulative_equal_weight_return": value - 1.0,
        "max_drawdown": _max_drawdown(returns),
        "return_observations": len(returns),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _render_report(metadata: dict, summaries: dict[str, dict]) -> str:
    period = metadata["period"]
    period_label = f"{period.get('start_date', '')} to {period.get('end_date', '')}"
    rows = []
    for name, metrics in summaries.items():

        def percent(field: str) -> str:
            value = metrics.get(field)
            return "NA" if value is None else f"{value:.2%}"

        rows.append(
            "<tr>"
            f"<th>{html.escape(name)}</th>"
            f"<td>{metrics.get('evaluated_days', 0)}</td>"
            f"<td>{metrics.get('mean_candidates', 0):.2f}</td>"
            f"<td>{percent('mean_precision')}</td>"
            f"<td>{percent('mean_recall')}</td>"
            f"<td>{percent('mean_f1')}</td>"
            f"<td>{percent('micro_precision')}</td>"
            f"<td>{percent('micro_recall')}</td>"
            f"<td>{percent('mean_return_5d')}</td>"
            f"<td>{percent('median_return_5d')}</td>"
            f"<td>{percent('cumulative_equal_weight_return')}</td>"
            f"<td>{percent('max_drawdown')}</td>"
            "</tr>"
        )
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><title>多路召回 B={metadata["cap"]} 质量评价</title>
<style>body{{font:14px/1.6 Segoe UI,'Microsoft YaHei',sans-serif;max-width:1200px;margin:32px auto;padding:0 20px;color:#18242d}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{padding:9px;border-bottom:1px solid #d8e0e5;text-align:right}}th:first-child{{text-align:left}}thead th{{background:#f1f4f5}}.note{{margin-top:18px;color:#52616b}}</style>
<h1>多路召回 B={metadata["cap"]} 质量评价</h1>
<p>运行 {html.escape(str(metadata["run_id"]))} · 标签 {html.escape(str(metadata["dataset_version"]))} · {html.escape(period_label)}</p>
<table><thead><tr><th>候选组合</th><th>有效日</th><th>日均候选</th><th>Precision</th><th>Recall</th><th>F1</th><th>微平均 Precision</th><th>微平均 Recall</th><th>平均未来5日收益</th><th>中位未来5日收益</th><th>累计诊断收益</th><th>最大回撤</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
<p class="note">累计诊断收益和最大回撤将每日候选的未来5日平均收益按信号日顺序复合。标签区间重叠，这两项不代表可交易账户净值或账户回撤。等数量随机扩容和固定预算配对结果见同目录的增量评估报告。</p>
</html>"""


def compute(
    run_root: Path,
    output_path: Path,
    cap: int = 500,
    *,
    dataset_root: Path | None = None,
    baseline_routes: tuple[str, ...] | None = None,
    added_routes: tuple[str, ...] | None = None,
) -> Path:
    run_root = run_root.resolve()
    recall_root = run_root / "recall"
    if cap <= 0:
        raise ValueError("Candidate cap must be positive")
    dataset_root = (
        Path("output/evaluation_datasets/recall_rank_targets/v2")
        if dataset_root is None
        else Path(dataset_root)
    ).resolve()
    labels_root = dataset_root / "labels"
    if not labels_root.is_dir():
        raise FileNotFoundError(f"Evaluation labels are missing under {labels_root}")
    recall_manifest_path = recall_root / "manifest.json"
    dataset_manifest_path = dataset_root / "manifest.json"
    if not recall_manifest_path.is_file() or not dataset_manifest_path.is_file():
        raise FileNotFoundError("Candidate and evaluation dataset manifests are required")
    with recall_manifest_path.open(encoding="utf-8-sig") as stream:
        recall_manifest = json.load(stream)
    with dataset_manifest_path.open(encoding="utf-8-sig") as stream:
        dataset_manifest = json.load(stream)
    if dataset_manifest.get("dataset_version") != "v2":
        raise ValueError("Multi-route target evaluation requires recall_rank_targets/v2")
    aliases = dataset_manifest.get("symbol_aliases", {})
    labels: dict[tuple[str, str], dict] = {}
    targets_by_day: dict[str, set[str]] = {}
    for path in labels_root.glob("*.csv"):
        for row in _csv(path):
            if row["label_status"] == "valid":
                identity = row.get("security_id") or row["symbol"]
                labels[(row["signal_date"], identity)] = row
                if row["recall_target"].lower() == "true":
                    targets_by_day.setdefault(row["signal_date"], set()).add(identity)
    target_counts = {day: len(targets) for day, targets in targets_by_day.items()}
    if (baseline_routes is None) != (added_routes is None):
        raise ValueError("baseline_routes and added_routes must be provided together")
    if baseline_routes is None:
        routes = [
            "momentum_60_skip_1",
            "intraday_price_elasticity_pearson",
            "intraday_price_elasticity_ols",
        ]
        combinations = {
            "momentum_only": routes[:1],
            "momentum_plus_pearson": routes[:2],
            "momentum_plus_ols": [routes[0], routes[2]],
            "momentum_plus_both": routes,
        }
    else:
        baseline_routes = tuple(dict.fromkeys(baseline_routes))
        added_routes = tuple(dict.fromkeys(added_routes or ()))
        if not baseline_routes or not added_routes or set(baseline_routes) & set(added_routes):
            raise ValueError("Route comparisons need disjoint, non-empty baseline and added routes")
        routes = [*baseline_routes, *added_routes]
        combinations = {"baseline_only": list(baseline_routes)}
        for route in added_routes:
            combinations[f"route_only_{route}"] = [route]
            combinations[f"baseline_plus_{route}"] = [*baseline_routes, route]
    date_root = recall_root / "holdings" / routes[0]
    dates = sorted(path.stem for path in date_root.glob("*.csv"))
    if not dates:
        raise FileNotFoundError(f"No frozen candidate files found under {date_root}")
    for route in routes:
        if not (recall_root / "holdings" / route).is_dir():
            raise FileNotFoundError(f"Frozen candidates are missing for route {route!r}")
    output_rows = []
    summaries = {}
    for name, selected_routes in combinations.items():
        daily = []
        for date_key in dates:
            symbols = []
            for route in selected_routes:
                for row in _csv(recall_root / "holdings" / route / f"{date_key}.csv"):
                    if int(row.get("rank", 0)) > 100 or row.get("side") != "long":
                        continue
                    identity = aliases.get(row["symbol"], row["symbol"])
                    if identity not in symbols:
                        symbols.append(identity)
            symbols = symbols[:cap]
            signal_date = f"{date_key[:4]}-{date_key[4:6]}-{date_key[6:]}"
            candidates = [
                labels[(signal_date, symbol)]
                for symbol in symbols
                if (signal_date, symbol) in labels
            ]
            target_count = target_counts.get(signal_date, 0)
            if not target_count:
                continue
            hits = sum(row["recall_target"].lower() == "true" for row in candidates)
            p = hits / len(candidates) if candidates else None
            r = hits / target_count
            f1 = 2 * p * r / (p + r) if p is not None and p + r else 0.0
            returns = [
                float(row["forward_return_5d"]) for row in candidates if row["forward_return_5d"]
            ]
            mean_return = sum(returns) / len(returns) if returns else None
            daily.append(
                {
                    "date": signal_date,
                    "candidates": len(candidates),
                    "hits": hits,
                    "targets": target_count,
                    "precision": p,
                    "recall": r,
                    "f1": f1,
                    "mean_return_5d": mean_return,
                }
            )
        summaries[name] = _metrics(daily)
        output_rows.extend({"combination": name, **row} for row in daily)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "combination",
        "date",
        "candidates",
        "hits",
        "targets",
        "precision",
        "recall",
        "f1",
        "mean_return_5d",
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output_rows)
    metadata = {
        "schema_version": 1,
        "cap": cap,
        "run_id": recall_manifest.get("run_id"),
        "dataset_version": dataset_manifest.get("dataset_version"),
        "period": {
            key: recall_manifest.get("configuration", {}).get("backtest", {}).get(key)
            for key in ("start_date", "end_date")
        },
        "dataset_root": str(dataset_root),
        "recall_manifest_sha256": _sha256(recall_manifest_path),
        "dataset_manifest_sha256": _sha256(dataset_manifest_path),
        "baseline_routes": list(baseline_routes) if baseline_routes else None,
        "added_routes": list(added_routes) if added_routes else None,
        "summaries": summaries,
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    output_path.with_suffix(".html").write_text(
        _render_report(metadata, summaries), encoding="utf-8"
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--baseline-routes", nargs="+")
    parser.add_argument("--added-routes", nargs="+")
    args = parser.parse_args()
    print(
        compute(
            args.run_root,
            args.output,
            args.cap,
            dataset_root=args.dataset_root,
            baseline_routes=tuple(args.baseline_routes) if args.baseline_routes else None,
            added_routes=tuple(args.added_routes) if args.added_routes else None,
        )
    )


if __name__ == "__main__":
    main()
