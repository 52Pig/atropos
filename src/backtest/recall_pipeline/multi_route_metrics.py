"""Report frozen Stage 1 candidates against v2 labels, without label-based refills."""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from math import prod
from recall.combine import round_robin_candidates
from .incremental_evaluation import (
    block_bootstrap_mean_interval,
    _random_expansion_metrics,
    DEFAULT_BLOCK_LENGTH,
    DEFAULT_BOOTSTRAP_ITERATIONS,
    DEFAULT_RANDOM_SEED,
)
from .recall_dashboard import render


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ratio(a, b):
    return a / b if b else None


def average(values):
    nums = [x for x in values if x is not None]
    return ratio(sum(nums), len(nums))


def _max_drawdown(returns):
    value = peak = 1.0
    dd = 0.0
    for r in returns:
        value *= 1 + r
        peak = max(peak, value)
        dd = min(dd, value / peak - 1)
    return dd if returns else None


def _metrics(rows):
    totals = {
        k: sum(r[k] for r in rows)
        for k in (
            "hits",
            "candidates",
            "targets",
            "pool",
            "sent",
            "truncated",
            "return_count",
            "hit_return_count",
            "hit_return_sum",
        )
    }
    h, n, p, m = map(totals.get, ("hits", "candidates", "targets", "pool"))
    returns = [r["mean_return_5d"] for r in rows if r["mean_return_5d"] is not None]
    means = {
        f"mean_{k}": average(r[k] for r in rows)
        for k in (
            "precision",
            "recall",
            "lift",
            "f1",
            "candidates",
            "sent",
            "hits",
            "targets",
            "pool",
            "fill",
            "pool_return",
            "excess_return",
            "hit_mean_return_5d",
        )
    }
    return {
        **means,
        "harmonic_of_means": ratio(
            2 * means["mean_precision"] * means["mean_recall"],
            means["mean_precision"] + means["mean_recall"],
        )
        if means["mean_precision"] is not None and means["mean_recall"] is not None
        else None,
        **totals,
        "evaluated_days": len(rows),
        "precision_days": sum(bool(r["candidates"]) for r in rows),
        "recall_days": sum(bool(r["targets"]) for r in rows),
        "empty_days": sum(not r["sent"] for r in rows),
        "full_days": sum(r["full"] for r in rows),
        "label_coverage": ratio(n, totals["sent"]),
        "micro_precision": ratio(h, n),
        "micro_recall": ratio(h, p),
        "micro_f1": ratio(2 * h, n + p),
        "micro_lift": ratio(h * m, n * p),
        "mean_return_5d": average(returns),
        "median_return_5d": median(returns) if returns else None,
        "micro_return_5d": ratio(sum(r["return_sum"] for r in rows), totals["return_count"]),
        "cumulative_equal_weight_return": prod(1 + x for x in returns) - 1 if returns else None,
        "max_drawdown": _max_drawdown(returns),
        "return_observations": len(returns),
        "hit_mean_return_5d": average(
            r["hit_mean_return_5d"] for r in rows if r["hit_mean_return_5d"] is not None
        ),
        "micro_hit_mean_return_5d": ratio(totals["hit_return_sum"], totals["hit_return_count"]),
        "hit_return_observations": totals["hit_return_count"],
    }


def _freeze(root, routes, aliases):
    dates = {r: {p.stem for p in (root / "holdings" / r).glob("*.csv")} for r in routes}
    if not dates[routes[0]] or len({frozenset(v) for v in dates.values()}) != 1:
        raise ValueError("Missing or misaligned frozen candidate dates")
    frozen = {}
    digest = hashlib.sha256()
    for key in sorted(dates[routes[0]]):
        day = f"{key[:4]}-{key[4:6]}-{key[6:]}"
        lists = {}
        for route in routes:
            path = root / "holdings" / route / f"{key}.csv"
            rows = sorted(
                (r for r in _csv(path) if r["side"] == "long"), key=lambda r: int(r["rank"])
            )
            lists[route] = [
                aliases.get(r["symbol"], r["symbol"]) for r in rows if 1 <= int(r["rank"]) <= 100
            ][:100]
        frozen[day] = lists
        digest.update(json.dumps([day, lists]).encode())
    return frozen, digest.hexdigest()


def _labels(root, frozen, quality):
    # v2 partitions are YYYYMM.csv. Bound memory to one month.
    for month in sorted({day[:7].replace("-", "") for day in frozen}):
        path = root / "labels" / f"{month}.csv"
        groups = defaultdict(dict)
        if path.exists():
            for row in _csv(path):
                day = row["signal_date"]
                if day not in frozen:
                    continue
                key = row.get("security_id") or row["symbol"]
                status = row["label_status"]
                flag = row["recall_target"].lower()
                if status == "valid" and flag not in ("true", "false"):
                    raise ValueError(f"Missing target {day} {key}")
                value = (
                    status,
                    flag == "true",
                    float(row["forward_return_5d"]) if row.get("forward_return_5d") else None,
                )
                if groups[day].setdefault(key, value) != value:
                    raise ValueError(f"Conflicting labels {day} {key}")
                if status != "valid":
                    quality["reasons"][row.get("reason") or status] += 1
        for day in frozen:
            if day[:7].replace("-", "") != month:
                continue
            labels = groups[day]
            counts = Counter(x[0] for x in labels.values())
            quality["labels"].update(counts)
            if not counts["valid"]:
                quality["excluded"][day] = (
                    "not_matured" if counts["not_matured"] else "unknown" if labels else "missing"
                )
                continue
            valid = {k: v[2] for k, v in labels.items() if v[0] == "valid"}
            yield day, valid, {k for k, v in labels.items() if v[0] == "valid" and v[1]}


def _day(day, lists, order, base, valid, targets, pool_return, cap):
    raw = round_robin_candidates(lists, order, 100 * len(order))
    sent = set(raw[:cap])
    eligible = sent & valid.keys()
    h, n, p, m = len(eligible & targets), len(eligible), len(targets), len(valid)
    returns = [valid[k] for k in sorted(eligible) if valid[k] is not None]
    mean = average(returns)
    hit_returns = [valid[k] for k in sorted(eligible & targets) if valid[k] is not None]
    hit_mean = average(hit_returns)
    result = dict(
        date=day,
        sent=len(sent),
        full=len(sent) == cap,
        fill=len(sent) / cap,
        truncated=len(raw) - len(sent),
        pool=m,
        targets=p,
        hits=h,
        candidates=n,
        precision=ratio(h, n),
        recall=ratio(h, p),
        f1=ratio(2 * h, n + p),
        lift=ratio(h * m, n * p),
        return_sum=sum(returns),
        return_count=len(returns),
        mean_return_5d=mean,
        hit_return_sum=sum(hit_returns),
        hit_return_count=len(hit_returns),
        hit_mean_return_5d=hit_mean,
        pool_return=pool_return,
        excess_return=mean - pool_return if mean is not None else None,
    )
    if order[: len(base)] != base or order == base:
        return result
    prior = set(round_robin_candidates(lists, base, cap))
    extra = set(round_robin_candidates(lists, order[len(base) :], 100 * len(order)))
    new = sent - prior
    lost = prior - sent
    joint = len(prior) == len(sent) == cap
    new_hits = len(new & targets)
    removed = len(lost & targets)
    count = len(eligible - prior)
    delta = ratio(new_hits - removed, p)
    random_metrics = _random_expansion_metrics(prior, new, targets, set(valid), p)
    baseline_candidates = len(prior & valid.keys())
    baseline_hits = len(prior & valid.keys() & targets)
    random_candidates = baseline_candidates + random_metrics["random_sample_count"]
    random_f1 = None
    if random_metrics["random_expected_hits"] is not None:
        random_hits = baseline_hits + random_metrics["random_expected_hits"]
        random_f1 = ratio(2 * random_hits, random_candidates + p)
    result.update(
        added=len(new),
        overlap=len(extra & prior),
        overlap_hits=len(extra & prior & targets),
        new_hits=new_hits,
        unique_precision=ratio(new_hits, count),
        unique_lift=ratio(new_hits * m, count * p),
        displaced=len(lost),
        lost_hits=removed,
        net_hits=new_hits - removed,
        delta=delta,
        joint=joint,
        fixed_delta=delta if joint else None,
        **random_metrics,
        random_expected_f1=random_f1,
        random_f1_advantage=(result["f1"] - random_f1 if random_f1 is not None else None),
    )
    return result


def _window(rows):
    return dict(
        start=rows[0]["date"],
        end=rows[-1]["date"],
        days=len(rows),
        **{
            k: average(r[k] for r in rows)
            for k in ("random_excess_recall", "random_f1_advantage", "fixed_delta", "fill")
        },
        positive=sum((r["random_excess_recall"] or 0) > 0 for r in rows),
        random_excess_hits=average(r["random_excess_hits"] for r in rows),
        observed=sum(r["random_excess_recall"] is not None for r in rows),
    )


def _comparison(rows, seed):
    full = [r for r in rows if r["joint"]]
    windows = [_window(rows[i - 252 : i]) for i in range(252, len(rows) + 1)]

    def interval(k):
        return block_bootstrap_mean_interval([r[k] for r in rows if r[k] is not None], seed=seed)

    keys = "added random_sample_count overlap overlap_hits new_hits unique_precision unique_lift random_expected_recall_increment random_expected_hits random_excess_hits random_excess_recall random_expected_f1 random_f1_advantage delta".split()
    return {
        **{k: average(r[k] for r in rows) for k in keys},
        "rolling_windows": len(windows),
        "rolling_positive_hit_window_fraction": average(
            float(w["random_excess_hits"] > 0)
            for w in windows
            if w["random_excess_hits"] is not None
        ),
        "rolling_positive_recall_window_fraction": average(
            float(w["random_excess_recall"] > 0)
            for w in windows
            if w["random_excess_recall"] is not None
        ),
        "micro_unique_precision": ratio(
            sum(r["new_hits"] for r in rows), sum(r["random_sample_count"] for r in rows)
        ),
        "positive": sum(r["random_excess_hits"] > 0 for r in rows),
        "negative": sum(r["random_excess_hits"] < 0 for r in rows),
        "zero": sum(r["random_excess_hits"] == 0 for r in rows),
        "joint_days": len(full),
        "random_days": len(rows),
        "unique_days": sum(r["unique_precision"] is not None for r in rows),
        "fixed": {
            k: average(r[k] for r in full)
            for k in (
                "added",
                "displaced",
                "new_hits",
                "lost_hits",
                "net_hits",
                "precision",
                "recall",
                "f1",
                "fixed_delta",
            )
        },
        "intervals": {
            k: interval(k)
            for k in (
                "random_excess_hits",
                "random_excess_recall",
                "random_f1_advantage",
                "fixed_delta",
            )
        },
        "windows": windows,
        "weakest": min(
            (w for w in windows if w["random_excess_recall"] is not None),
            key=lambda w: w["random_excess_recall"],
            default=None,
        ),
    }


def _external(root, routes):
    path = root / "factor_catalog.json"
    entries = {f["name"]: f for f in _read(path)} if path.exists() else {}
    result = {}
    for name in routes:
        f = entries.get(name, {})
        metrics = f.get("metrics", {}).get("horizons", {}).get("5", {})
        stats = f.get("backtests", {}).get("long", {}).get("stats", {})
        account = root / "backtests" / name / "long" / "backtest.json"
        if account.exists():
            stats = _read(account)["stats"]
        result[name] = {
            "version": f.get("version"),
            **{
                key + suffix: metrics.get(key, {}).get(field)
                for key in ("ic", "rank_ic")
                for suffix, field in (("", "mean"), ("ir", "icir"))
            },
            **{
                key: stats.get(key)
                for key in ("annual_return", "max_drawdown", "sharpe_ratio", "annual_volatility")
            },
        }
    return result


def compute(
    run_root: Path,
    output_path: Path,
    cap: int = 500,
    *,
    dataset_root=None,
    baseline_routes=None,
    added_routes=None,
    seed=DEFAULT_RANDOM_SEED,
) -> Path:
    root = run_root.resolve() / "recall"
    dataset = Path(dataset_root or "output/evaluation_datasets/recall_rank_targets/v2").resolve()
    if cap <= 0 or output_path.suffix.lower() != ".csv" or dataset in output_path.resolve().parents:
        raise ValueError("Use a positive cap and a CSV output outside the dataset")
    manifest = _read(root / "manifest.json")
    data = _read(dataset / "manifest.json")
    if data["dataset_version"] != "v2" or manifest.get("status", "complete") != "complete":
        raise ValueError("Require complete run and v2 labels")
    if not (dataset / "labels").is_dir():
        raise FileNotFoundError(dataset / "labels")
    legacy = baseline_routes is None and added_routes is None
    if legacy:
        baseline_routes = ["momentum_60_skip_1"]
        added_routes = ["intraday_price_elasticity_pearson", "intraday_price_elasticity_ols"]
    base = list(dict.fromkeys(baseline_routes or []))
    added = list(dict.fromkeys(added_routes or []))
    if not base or not added or set(base) & set(added):
        raise ValueError("Need disjoint nonempty baseline and added routes")
    routes = base + added
    combinations = {"momentum_only" if legacy else "baseline_only": base}
    for route in routes:
        if [route] != base:
            combinations["route_only_" + route] = [route]
    for route in added:
        name = "momentum_plus_" + route.split("_")[-1] if legacy else "baseline_plus_" + route
        combinations[name] = base + [route]
    if len(added) > 1:
        combinations["momentum_plus_both" if legacy else "all_routes"] = routes
    if len(combinations) != len(set(tuple(v) for v in combinations.values())):
        raise ValueError("Duplicate combinations")
    frozen, digest = _freeze(root, routes, data.get("symbol_aliases", {}))
    quality = dict(
        na_reasons={
            "rates": "无有效日或分母为零",
            "returns": "无有效收益观测",
            "fixed": "无共同满额日或当日无达标股票",
            "intervals": "少于20个有效观测",
            "windows": "少于252个成熟日或无有效分母",
            "external": "原运行未提供对应因子或账户统计",
            "manifest": "原运行未记录",
        },
        labels=Counter(),
        reasons=Counter(),
        excluded={},
        rejects=Counter(),
    )
    coverage = root / "coverage.csv"
    if coverage.exists():
        for row in _csv(coverage):
            if row.get("signal_date") in frozen and row.get("rejected_reasons"):
                quality["rejects"].update(json.loads(row["rejected_reasons"]))
    daily = {name: [] for name in combinations}
    for day, valid, targets in _labels(dataset, frozen, quality):
        pool_return = average(valid.values())
        for name, order in combinations.items():
            daily[name].append(
                _day(day, frozen[day], order, base, valid, targets, pool_return, cap)
            )
    summaries = {name: _metrics(rows) for name, rows in daily.items()}
    comparisons = {
        name: _comparison(daily[name], seed)
        for name, order in combinations.items()
        if order[: len(base)] == base and order != base
    }
    annual = {}
    for name, rows in daily.items():
        for year in sorted({r["date"][:4] for r in rows}):
            group = [r for r in rows if r["date"].startswith(year)]
            annual[f"{year} / {name}"] = {
                **_metrics(group),
                **(
                    _window(group)
                    if name in comparisons
                    else dict(
                        random_excess_recall=None,
                        random_f1_advantage=None,
                        fixed_delta=None,
                        random_excess_hits=None,
                    )
                ),
            }
    info = {
        k: manifest.get(k)
        for k in (
            "run_id",
            "code_fingerprint",
            "data_fingerprint",
            "config_fingerprint",
            "git_commit",
            "git_worktree_dirty",
            "created_at_utc",
        )
    }
    info.update(
        schema_version=3,
        evaluator_sha256=_sha256(Path(__file__)),
        input_files_count=len(manifest.get("input_files") or []),
        cap=cap,
        dataset_version="v2",
        dataset_root=str(dataset),
        period={"start_date": min(frozen), "end_date": max(frozen)},
        signal_days=len(frozen),
        effective_days=len(next(iter(daily.values()))),
        recall_manifest_sha256=_sha256(root / "manifest.json"),
        dataset_manifest_sha256=_sha256(dataset / "manifest.json"),
        holdings_sha256=digest,
        merge="round_robin_candidates",
        baseline_routes=base,
        added_routes=added,
        route_k=dict.fromkeys(routes, 100),
        bootstrap=dict(
            seed=seed,
            block=DEFAULT_BLOCK_LENGTH,
            iterations=DEFAULT_BOOTSTRAP_ITERATIONS,
        ),
    )
    info["evaluation_id"] = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[
        :20
    ]
    report = dict(
        **info,
        quality=quality,
        combinations=combinations,
        summaries=summaries,
        comparisons=comparisons,
        annual=annual,
        external=_external(root, routes),
    )

    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    page = render(report)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the same CSV header even when every signal is immature.
    sample = _day("", dict.fromkeys(routes, []), routes, base, {}, set(), None, cap)
    with output_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["combination", *sample])
        writer.writeheader()
        for name, rows in daily.items():
            writer.writerows(dict(combination=name, **row) for row in rows)
    output_path.with_suffix(".json").write_text(payload, encoding="utf-8")
    output_path.with_suffix(".html").write_text(page, encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--baseline-routes", nargs="+")
    parser.add_argument("--added-routes", nargs="+")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    args = parser.parse_args()
    print(
        compute(
            args.run_root,
            args.output,
            args.cap,
            dataset_root=args.dataset_root,
            seed=args.seed,
            baseline_routes=tuple(args.baseline_routes) if args.baseline_routes else None,
            added_routes=tuple(args.added_routes) if args.added_routes else None,
        )
    )


if __name__ == "__main__":
    main()
