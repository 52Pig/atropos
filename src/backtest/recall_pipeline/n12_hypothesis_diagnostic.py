"""Describe frozen N-12 feature hypotheses within the missed-target pool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


HYPOTHESES = {
    "H1_range_expansion": (
        "range_width_20d",
        "range_width_60d",
        "volatility_20d",
        "amplitude",
    ),
    "H2_low_recovery_long_trend": (
        "distance_to_prior_low_20d",
        "distance_to_prior_low_60d",
        "close_to_ma144",
        "close_to_ma288",
        "long_ma_alignment_count",
    ),
}
QUANTILES = (0.05, 0.10, 0.20)


def _weighted_percentile(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights) - sorted_weights / 2
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = cumulative / sorted_weights.sum()
    return ranks


def _weighted_cutoff(scores: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    target_weight = (1 - quantile) * weights.sum()
    index = int(np.searchsorted(cumulative, target_weight, side="left"))
    return float(sorted_scores[min(index, len(sorted_scores) - 1)])


def run(sample_path: Path, sampling_path: Path, output_root: Path) -> dict:
    features = sorted({name for names in HYPOTHESES.values() for name in names})
    columns = ["signal_date", "target_group", *features]
    frame = pd.read_csv(sample_path, usecols=lambda column: column in set(columns))
    sample_info = pd.read_csv(sampling_path)
    sample_info = sample_info[
        sample_info["target_group"].isin(["residual_target", "residual_non_target"])
    ]
    sample_info["sampling_weight"] = sample_info["population_rows"] / sample_info[
        "sampled_rows"
    ].replace(0, np.nan)
    frame = frame[frame["target_group"].isin(["residual_target", "residual_non_target"])].copy()
    for feature in features:
        frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
    frame = frame.merge(
        sample_info[["signal_date", "target_group", "sampling_weight"]],
        on=["signal_date", "target_group"],
        how="left",
        validate="many_to_one",
    )

    daily_rows = []
    for date, day in frame.groupby("signal_date", sort=True):
        valid = day[day["sampling_weight"].notna()].copy()
        if valid.empty:
            continue
        weights = valid["sampling_weight"].to_numpy(dtype=float)
        target = valid["target_group"].eq("residual_target").to_numpy()
        for feature in features:
            values = valid[feature].to_numpy(dtype=float)
            finite = np.isfinite(values)
            if finite.sum() < 20:
                valid[f"rank_{feature}"] = np.nan
                continue
            rank = np.full(len(valid), np.nan)
            rank[finite] = _weighted_percentile(values[finite], weights[finite])
            valid[f"rank_{feature}"] = rank
        for hypothesis, components in HYPOTHESES.items():
            component_ranks = valid[[f"rank_{feature}" for feature in components]]
            valid["score"] = component_ranks.mean(axis=1, skipna=True)
            has_score = valid["score"].notna().to_numpy()
            if has_score.sum() < 20:
                continue
            scores = valid.loc[has_score, "score"].to_numpy(dtype=float)
            score_weights = weights[has_score]
            score_targets = target[has_score]
            total_target_weight = float(score_weights[score_targets].sum())
            total_weight = float(score_weights.sum())
            prevalence = total_target_weight / total_weight if total_weight else float("nan")
            for quantile in QUANTILES:
                cutoff = _weighted_cutoff(scores, score_weights, quantile)
                selected = scores >= cutoff
                selected_weight = float(score_weights[selected].sum())
                selected_target_weight = float(score_weights[selected & score_targets].sum())
                daily_rows.append(
                    {
                        "signal_date": date,
                        "year": date[:4],
                        "hypothesis": hypothesis,
                        "top_fraction": quantile,
                        "actual_selected_fraction": selected_weight / total_weight,
                        "estimated_selected_population": selected_weight,
                        "estimated_target_precision": selected_target_weight / selected_weight
                        if selected_weight
                        else np.nan,
                        "target_capture_rate": selected_target_weight / total_target_weight
                        if total_target_weight
                        else np.nan,
                        "lift_over_missed_pool": (selected_target_weight / selected_weight)
                        / prevalence
                        if selected_weight and prevalence
                        else np.nan,
                    }
                )

    daily = pd.DataFrame(daily_rows)
    output_root.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output_root / "hypothesis_daily.csv", index=False)
    summaries = []
    annual_rows = []
    rng = np.random.default_rng(20261226)
    for (hypothesis, quantile), values in daily.groupby(["hypothesis", "top_fraction"]):
        daily_precision = values["estimated_selected_population"].to_numpy(dtype=float)
        weights = daily_precision
        precision_values = values["estimated_target_precision"].to_numpy(dtype=float)
        precision = float(np.average(precision_values, weights=weights))
        capture = float(values["target_capture_rate"].mean())
        lift = float(values["lift_over_missed_pool"].mean())
        year_capture = []
        for year, annual in values.groupby("year"):
            annual_rows.append(
                {
                    "year": year,
                    "hypothesis": hypothesis,
                    "top_fraction": quantile,
                    "precision": float(
                        np.average(
                            annual["estimated_target_precision"],
                            weights=annual["estimated_selected_population"],
                        )
                    ),
                    "target_capture_rate": float(annual["target_capture_rate"].mean()),
                    "lift_over_missed_pool": float(annual["lift_over_missed_pool"].mean()),
                    "days": int(len(annual)),
                }
            )
            year_capture.append(float(annual["target_capture_rate"].mean()))
        block_values = values["estimated_target_precision"].to_numpy(dtype=float)
        bootstrap = []
        for _ in range(2000):
            starts = rng.integers(0, len(block_values), size=int(np.ceil(len(block_values) / 20)))
            indices = (starts[:, None] + np.arange(20)) % len(block_values)
            sample = block_values[indices.ravel()[: len(block_values)]]
            bootstrap.append(float(np.nanmean(sample)))
        lower, upper = np.quantile(bootstrap, [0.025, 0.975])
        summaries.append(
            {
                "hypothesis": hypothesis,
                "top_fraction": quantile,
                "mean_precision": precision,
                "precision_ci95_low": float(lower),
                "precision_ci95_high": float(upper),
                "mean_target_capture_rate": capture,
                "mean_lift_over_missed_pool": lift,
                "positive_years_capture": int(sum(value > 0 for value in year_capture)),
                "years": len(year_capture),
                "effective_days": int(len(values)),
            }
        )
    summary_frame = pd.DataFrame(summaries)
    annual_frame = pd.DataFrame(annual_rows)
    summary_frame.to_csv(output_root / "hypothesis_summary.csv", index=False)
    annual_frame.to_csv(output_root / "hypothesis_annual.csv", index=False)
    summary_table = summary_frame.to_html(index=False, float_format=lambda value: f"{value:.6g}")
    annual_table = annual_frame.to_html(index=False, float_format=lambda value: f"{value:.6g}")
    manifest = {
        "analysis": "label-assisted score-distribution diagnostic",
        "score_components": HYPOTHESES,
        "sampling_weighted": True,
        "candidate_generation": False,
        "strategy_backtest": False,
        "summary": summaries,
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = f"""<!doctype html><meta charset='utf-8'><title>N-12 假设分数诊断</title>
<h1>N-12 两个特征假设的样本内诊断</h1>
<p>分数仅由 T 日可见特征构成，标签只用于事后计算诊断指标。样本限制为现有基线漏选池的固定随机抽样，并按抽样权重还原组别规模。这不是全评价池候选生成，不是新增路由回测，不能据此声称 Recall 增益。</p>
<p>H1：20/60 日区间宽度、20 日波动率和日内振幅的日期内加权百分位均值。H2：距 20/60 日低点、MA144/288 位置及长均线排列数的日期内加权百分位均值。</p>
<p>日期区块置信区间、目标捕获率和 Lift 是同一段已用于探索的 2021–2025 标签诊断。所有公式和 Top 比例都是研究对照，必须在全评价池候选生成前重新冻结。</p>
<h2>汇总</h2>{summary_table}<h2>年度稳定性</h2>{annual_table}</html>"""
    (output_root / "report.html").write_text(report, encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--sampling", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.sample, args.sampling, args.output_root),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
