"""Compute B=500 multi-route quality metrics from frozen recall outputs."""

from __future__ import annotations

import argparse
import csv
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
    precision = [row["precision"] for row in rows]
    recall = [row["recall"] for row in rows]
    f1 = [row["f1"] for row in rows]
    returns = [row["mean_return_5d"] for row in rows]
    hits = sum(row["hits"] for row in rows)
    candidates = sum(row["candidates"] for row in rows)
    targets = sum(row["targets"] for row in rows)
    value = 1.0
    for daily_return in returns:
        value *= 1.0 + daily_return
    return {
        "evaluated_days": len(rows),
        "mean_candidates": sum(row["candidates"] for row in rows) / len(rows),
        "mean_precision": sum(precision) / len(rows),
        "mean_recall": sum(recall) / len(rows),
        "mean_f1": sum(f1) / len(rows),
        "micro_precision": hits / candidates if candidates else None,
        "micro_recall": hits / targets if targets else None,
        "mean_return_5d": sum(returns) / len(rows),
        "median_return_5d": sorted(returns)[len(returns) // 2],
        "cumulative_equal_weight_return": value - 1.0,
        "max_drawdown": _max_drawdown(returns),
    }


def compute(run_root: Path, output_path: Path, cap: int = 500) -> Path:
    run_root = run_root.resolve()
    recall_root = run_root / "recall"
    labels_root = Path("output/evaluation_datasets/recall_rank_targets/v2/labels").resolve()
    labels: dict[tuple[str, str], dict] = {}
    target_counts: dict[str, int] = {}
    for path in labels_root.glob("*.csv"):
        for row in _csv(path):
            if row["label_status"] == "valid" and row["forward_return_5d"]:
                labels[(row["signal_date"], row["symbol"])] = row
                if row["recall_target"].lower() == "true":
                    target_counts[row["signal_date"]] = target_counts.get(row["signal_date"], 0) + 1
    routes = [
        "momentum_60_skip_1",
        "intraday_price_elasticity_pearson",
        "intraday_price_elasticity_ols",
    ]
    dates = sorted(path.stem for path in (recall_root / "holdings" / routes[0]).glob("*.csv"))
    combinations = {
        "momentum_only": routes[:1],
        "momentum_plus_pearson": routes[:2],
        "momentum_plus_ols": [routes[0], routes[2]],
        "momentum_plus_both": routes,
    }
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
                    if row["symbol"] not in symbols:
                        symbols.append(row["symbol"])
            symbols = symbols[:cap]
            signal_date = f"{date_key[:4]}-{date_key[4:6]}-{date_key[6:]}"
            candidates = [
                labels[(signal_date, symbol)]
                for symbol in symbols
                if (signal_date, symbol) in labels
            ]
            target_count = target_counts.get(signal_date, 0)
            if not candidates or not target_count:
                continue
            hits = sum(row["recall_target"].lower() == "true" for row in candidates)
            p = hits / len(candidates)
            r = hits / target_count
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            mean_return = sum(float(row["forward_return_5d"]) for row in candidates) / len(
                candidates
            )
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
    with output_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output_rows)
    output_path.with_suffix(".json").write_text(
        json.dumps({"cap": cap, "summaries": summaries}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=500)
    args = parser.parse_args()
    print(compute(args.run_root, args.output, args.cap))


if __name__ == "__main__":
    main()
