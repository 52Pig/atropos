"""Report frozen Stage 1 candidates against v2 labels, without label-based refills."""

from __future__ import annotations
import argparse
import csv
import hashlib
import math
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from math import prod
import numpy as np
from recall.combine import DEFAULT_MERGED_CAP, round_robin_candidates
from .incremental_evaluation import (
    block_bootstrap_mean_interval,
    _random_expansion_metrics,
    DEFAULT_BLOCK_LENGTH,
    DEFAULT_BOOTSTRAP_ITERATIONS,
    DEFAULT_RANDOM_SEED,
)
from .recall_dashboard import render
from .metrics import average_ranks, ic_series_summary, safe_correlation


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


def _freeze(root, routes, aliases, route_k=100):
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
                aliases.get(r["symbol"], r["symbol"])
                for r in rows
                if 1 <= int(r["rank"]) <= route_k
            ][:route_k]
        frozen[day] = lists
        digest.update(json.dumps([day, lists]).encode())
    return frozen, digest.hexdigest()


def _label_days(root, frozen, quality):
    # v2 partitions are YYYYMM.csv. Bound memory to one month.
    for month in sorted({day[:7].replace("-", "") for day in frozen}):
        path = root / "labels" / f"{month}.csv"
        groups = defaultdict(dict)
        liquidity = defaultdict(dict)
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
                if status == "valid" and row.get("adv20"):
                    amount = float(row["adv20"])
                    if math.isfinite(amount) and amount > 0:
                        liquidity[day].setdefault(key, amount)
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
            targets = {k for k in valid if labels[k][1]}
            yield day, valid, targets, liquidity[day]


def _labels(root, frozen, quality):
    for day, valid, targets, _ in _label_days(root, frozen, quality):
        yield day, valid, targets


def _day(day, lists, order, base, valid, targets, pool_return, cap):
    raw = round_robin_candidates(lists, order, sum(len(lists[r]) for r in order))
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
    extra = set(
        round_robin_candidates(lists, order[len(base) :], sum(len(lists[r]) for r in order))
    )
    new = sent - prior
    lost = prior - sent
    joint = len(prior) == len(sent) == cap
    unique_returns = [valid[k] for k in sorted(new & valid.keys()) if valid[k] is not None]
    unique_hit_returns = [valid[k] for k in sorted(new & targets) if valid[k] is not None]
    uncapped = extra - set().union(*(lists[r] for r in base))
    new_hits = len(new & targets)
    removed = len(lost & targets)
    count = len(eligible - prior)
    delta = ratio(new_hits - removed, p)
    random_metrics = _random_expansion_metrics(prior, new, targets, set(valid), p)
    retained_baseline = prior - lost
    retained_baseline_candidates = len(retained_baseline & valid.keys())
    retained_baseline_hits = len(retained_baseline & valid.keys() & targets)
    random_candidates = retained_baseline_candidates + random_metrics["random_sample_count"]
    random_f1 = None
    if random_metrics["random_expected_hits"] is not None:
        random_hits = retained_baseline_hits + random_metrics["random_expected_hits"]
        random_f1 = ratio(2 * random_hits, random_candidates + p)
    result.update(
        added=len(new),
        uncapped_unique=len(uncapped),
        residual_recall=ratio(new_hits, len(targets - prior)),
        unique_return_sum=sum(unique_returns),
        unique_return_count=len(unique_returns),
        unique_hit_return_sum=sum(unique_hit_returns),
        unique_hit_return_count=len(unique_hit_returns),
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

    keys = "added uncapped_unique residual_recall net_hits random_sample_count overlap overlap_hits new_hits unique_precision unique_lift random_expected_recall_increment random_expected_hits random_excess_hits random_excess_recall random_expected_f1 random_f1_advantage delta".split()
    return {
        **{k: average(r[k] for r in rows) for k in keys},
        **{
            prefix + "_count": sum(r[prefix + "_count"] for r in rows)
            for prefix in ("unique_return", "unique_hit_return")
        },
        **{
            prefix + "_mean": ratio(
                sum(r[prefix + "_sum"] for r in rows), sum(r[prefix + "_count"] for r in rows)
            )
            for prefix in ("unique_return", "unique_hit_return")
        },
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


def _route_diagnostics(path, aliases, valid, route_k=100):
    pairs = {}
    for row in _csv(path):
        if row["side"] != "long" or not 1 <= int(row["rank"]) <= route_k:
            continue
        symbol = aliases.get(row["symbol"], row["symbol"])
        value = valid.get(symbol)
        if value is not None and math.isfinite(value):
            pairs.setdefault(symbol, (row.get("score"), value))

    scored = [(float(score), value) for score, value in pairs.values() if score]
    scored = [(score, value) for score, value in scored if math.isfinite(score)]
    return (*_correlations(scored), average(value for _, value in pairs.values()))


def _correlations(pairs):
    scores, returns = np.asarray(pairs, dtype=float).reshape(-1, 2).T
    return (
        safe_correlation(scores, returns),
        safe_correlation(average_ranks(scores), average_ranks(returns)),
    )


def _pool_diagnostics(valid, symbols, liquidity, mean_return):
    pairs = [
        (liquidity[symbol], valid[symbol])
        for symbol in sorted(symbols)
        if symbol in liquidity and valid[symbol] is not None and math.isfinite(valid[symbol])
    ]
    return (*_correlations(pairs), mean_return)


def _return_diagnostics(values):
    returns = np.asarray([value for value in values if value is not None], dtype=float)
    count = len(returns)
    if not count:
        return dict(
            annual_return=None,
            max_drawdown=None,
            sharpe_ratio=None,
            annual_volatility=None,
            strategy_return_observations=0,
        )
    scale = 252 / 5
    # Use daily-equivalent changes for the date-indexed diagnostic curve.
    wealth = np.r_[1.0, np.cumprod(np.power(1 + returns, 1 / 5))]
    volatility = float(returns.std(ddof=1)) if count > 1 else None
    return dict(
        annual_return=float(wealth[-1] ** (252 / count) - 1),
        max_drawdown=float(np.min(wealth / np.maximum.accumulate(wealth) - 1)),
        sharpe_ratio=float(returns.mean() / volatility * math.sqrt(scale)) if volatility else None,
        annual_volatility=volatility * math.sqrt(scale) if volatility is not None else None,
        strategy_return_observations=count,
    )


def _external(root, diagnostics, references, dataset_version):
    path = root / "factor_catalog.json"
    versions = {row["name"]: row.get("version") for row in _read(path)} if path.exists() else {}
    result = {}
    for route, rows in {**references, **diagnostics}.items():
        ic = ic_series_summary([row[0] for row in rows])
        rank_ic = ic_series_summary([row[1] for row in rows])
        result[route] = dict(
            version=dataset_version if route in references else versions.get(route),
            ic=ic["mean"],
            icir=ic["icir"],
            rank_ic=rank_ic["mean"],
            rank_icir=rank_ic["icir"],
            ic_days=ic["observations"],
            rank_ic_days=rank_ic["observations"],
            **_return_diagnostics(row[2] for row in rows),
        )
    return result


def compute(
    run_root: Path,
    output_path: Path,
    cap: int = DEFAULT_MERGED_CAP,
    *,
    dataset_root=None,
    baseline_routes=None,
    added_routes=None,
    seed=DEFAULT_RANDOM_SEED,
    include_joint=True,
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
    if include_joint and len(added) > 1:
        combinations["momentum_plus_both" if legacy else "all_routes"] = routes
    if len(combinations) != len(set(tuple(v) for v in combinations.values())):
        raise ValueError("Duplicate combinations")
    # 新日频实验沿用冻结清单的共同上限，旧实验缺少该字段时仍按 100 回放。
    route_k = manifest.get("k", 100)
    if type(route_k) is not int or not 1 <= route_k <= 150:
        raise ValueError("Invalid frozen route size")
    frozen, digest = _freeze(root, routes, data.get("symbol_aliases", {}), route_k)
    quality = dict(
        na_reasons={
            "rates": "无有效日或分母为零",
            "returns": "无有效收益观测",
            "fixed": "无共同满额日或当日无达标股票",
            "intervals": "少于20个有效观测",
            "windows": "少于252个成熟日或无有效分母",
            "external": "缺少有效收益或有效分数，或相关性分母为零",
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
    aliases = data.get("symbol_aliases", {})
    diagnostics = {route: [] for route in routes}
    references = {"standard_dataset_all": [], "standard_dataset_hits": []}
    top30 = {route: [] for route in added}
    for day, valid, targets, liquidity in _label_days(dataset, frozen, quality):
        pool_return = average(valid.values())
        hit_return = average(valid[symbol] for symbol in sorted(targets))
        references["standard_dataset_all"].append(
            _pool_diagnostics(valid, valid, liquidity, pool_return)
        )
        references["standard_dataset_hits"].append(
            _pool_diagnostics(valid, targets, liquidity, hit_return)
        )
        day_key = day.replace("-", "")
        for route in routes:
            path = root / "holdings" / route / f"{day_key}.csv"
            diagnostics[route].append(_route_diagnostics(path, aliases, valid, route_k))
        for route in added:
            top30[route].append(
                _day(
                    day,
                    {route: frozen[day][route][:30]},
                    [route],
                    base,
                    valid,
                    targets,
                    pool_return,
                    30,
                )
            )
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
        include_joint=include_joint,
        research_notes=manifest.get("research_notes", []),
        route_k=dict.fromkeys(routes, route_k),
        bootstrap=dict(
            seed=seed,
            block=DEFAULT_BLOCK_LENGTH,
            iterations=DEFAULT_BOOTSTRAP_ITERATIONS,
        ),
        random_f1_control=(
            "retain_baseline_candidates_not_displaced_by_the_route_and_replace_actual_entrants"
            "_with_an_equal_count_random_draw_from_the_remaining_valid_pool"
        ),
    )
    info["evaluation_id"] = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[
        :20
    ]
    external = _external(root, diagnostics, references, data["dataset_version"])
    report = dict(
        **info,
        quality=quality,
        combinations=combinations,
        summaries=summaries,
        comparisons=comparisons,
        top30={k: _metrics(v) for k, v in top30.items()},
        annual=annual,
        standard_dataset_ic_score="adv20",
        external=external,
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
    parser.add_argument("--cap", type=int, default=DEFAULT_MERGED_CAP)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--baseline-routes", nargs="+")
    parser.add_argument("--added-routes", nargs="+")
    parser.add_argument("--individual-only", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    args = parser.parse_args()
    print(
        compute(
            args.run_root,
            args.output,
            args.cap,
            dataset_root=args.dataset_root,
            seed=args.seed,
            include_joint=not args.individual_only,
            baseline_routes=tuple(args.baseline_routes) if args.baseline_routes else None,
            added_routes=tuple(args.added_routes) if args.added_routes else None,
        )
    )


if __name__ == "__main__":
    main()
