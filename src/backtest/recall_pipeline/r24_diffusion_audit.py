"""Label-free coverage audit for the exploratory R-24 diffusion routes."""

import logging
from collections import Counter, defaultdict
from itertools import combinations

from recall.recall_r24_market_diffusion import PARAMETERS, R24MarketDiffusion

from .point_in_time import PointInTimeDataSource
from .storage import sha256_file, write_json


logger = logging.getLogger(__name__)
COVERAGE_MINIMUMS = {
    "seed_day_fraction": 0.80,
    "candidate_day_fraction": 0.80,
    "seed_vector_coverage": 0.90,
    "sector_coverage": 0.90,
}


def audit_market_diffusion(runner):
    factors = runner._build_factors()
    if any(type(factor) is not R24MarketDiffusion for factor in factors) or not factors:
        raise ValueError("r24-audit requires a configuration containing only R-24 diffusion routes")
    days = runner._signal_dates()
    if not days:
        raise ValueError("No R-24 signal dates")
    files = sorted({p for factor in factors for p in factor.snapshot_files(days)})
    snapshot_hashes = {str(path): sha256_file(path) for path in files}
    source = runner._get_memory_source(factors)
    root = runner.run_root / "r24_audit"
    if (root / "manifest.json").exists():
        raise FileExistsError(f"R-24 audit already exists: {root}")
    outputs = {}
    yearly = defaultdict(lambda: defaultdict(Counter))
    seed_frequency = defaultdict(lambda: defaultdict(Counter))
    for day_index, day in enumerate(days, 1):
        view = PointInTimeDataSource(source, day)
        universe = [s for s in view.get_universe(day) if s != runner.config.backtest.benchmark]
        daily = {}
        for factor in factors:
            scores = factor.compute(universe, day, view)
            diag = factor.last_diagnostics
            year = str(day.year)
            if set(scores) & set(diag["raw_seeds"]):
                raise ValueError(f"Seed leaked into candidates on {day}: {factor.name}")
            counts = yearly[factor.name][year]
            counts.update(
                days=1,
                enough_seeds=len(diag["usable_seeds"]) >= 5,
                enough_candidates=len(scores) >= 20,
                raw_seeds=len(diag["raw_seeds"]),
                usable_seeds=len(diag["usable_seeds"]),
                missing_sector=diag["rejected"].get("missing_sector", 0),
                eligible_features=diag["eligible_features"],
            )
            seed_frequency[factor.name][year].update(diag["raw_seeds"])
            industry_counts = Counter(s for s in diag["seed_industries"].values() if s)
            daily[factor.name] = {
                **diag,
                "top_seed_industry_fraction": (
                    max(industry_counts.values()) / len(diag["raw_seeds"])
                    if industry_counts
                    else None
                ),
                "candidates": [
                    {"symbol": s, "score": score, "rank": rank}
                    for rank, (s, score) in enumerate(scores.items(), 1)
                ],
            }
        overlaps = {}
        for left, right in combinations(daily, 2):
            a, b = [{row["symbol"] for row in daily[name]["candidates"]} for name in (left, right)]
            overlaps[f"{left} / {right}"] = len(a & b) / len(a | b) if a or b else None
        path = write_json(
            root / "daily" / f"{day:%Y%m%d}.json", {"routes": daily, "candidate_jaccard": overlaps}
        )
        outputs[path.relative_to(root).as_posix()] = sha256_file(path)
        if day_index == 1 or day_index % 20 == 0 or day_index == len(days):
            logger.info("R-24 audit %s/%s: %s", day_index, len(days), day)

    summary = {}
    for factor in factors:
        summary[factor.name] = {}
        for year, counts in yearly[factor.name].items():
            sector_denominator = counts["eligible_features"] + counts["missing_sector"]
            row = {
                **counts,
                "seed_day_fraction": counts["enough_seeds"] / counts["days"],
                "candidate_day_fraction": counts["enough_candidates"] / counts["days"],
                "seed_vector_coverage": (
                    counts["usable_seeds"] / counts["raw_seeds"]
                    if counts["raw_seeds"] and factor.scoring != "direct"
                    else None
                ),
                "sector_coverage": (
                    counts["eligible_features"] / sector_denominator
                    if sector_denominator and factor.trigger != "trading_structure"
                    else None
                ),
                "top_seeds": seed_frequency[factor.name][year].most_common(10),
            }
            applicable = set(COVERAGE_MINIMUMS)
            if factor.scoring == "direct":
                applicable.remove("seed_vector_coverage")
            if factor.trigger == "trading_structure":
                applicable.remove("sector_coverage")
            row["coverage_failures"] = [
                key
                for key in sorted(applicable)
                if row[key] is None or row[key] < COVERAGE_MINIMUMS[key]
            ]
            summary[factor.name][year] = row
    if any(sha256_file(path) != snapshot_hashes[str(path)] for path in files):
        raise ValueError("Quarterly vector inputs changed during R-24 audit")
    path = write_json(
        root / "manifest.json",
        {
            "stage": "r24_label_free_audit",
            "run_id": runner.run_id,
            "input_data_fingerprint": runner.data_fingerprint,
            "code_fingerprint": runner.code_fingerprint,
            "routes": runner.config.factors,
            "parameters": PARAMETERS,
            "coverage_minimums": COVERAGE_MINIMUMS,
            "snapshots": snapshot_hashes,
            "summary": summary,
            "outputs": outputs,
        },
    )
    return {"manifest": str(path), "signal_days": len(days), "summary": summary}
