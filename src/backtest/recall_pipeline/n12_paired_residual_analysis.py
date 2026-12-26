"""Compare missed targets with missed non-targets using date-paired analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import ttest_1samp


GROUP_TARGET = "residual_target"
GROUP_CONTROL = "residual_non_target"
MATCH_COLUMNS = ("signal_close", "adv20", "market_cap")
FEATURES = (
    "return_1d",
    "return_5d",
    "return_20d",
    "return_60d",
    "volatility_20d",
    "amplitude",
    "close_location",
    "amount_median_ratio_20d",
    "volume_median_ratio_20d",
    "distance_to_prior_high_20d",
    "distance_to_prior_low_20d",
    "distance_to_prior_high_60d",
    "distance_to_prior_low_60d",
    "range_width_20d",
    "range_width_60d",
    "body_ratio",
    "upper_shadow_ratio",
    "lower_shadow_ratio",
    "small_range_days_10d",
    "compression_ratio_10_20",
    "positive_days_10d",
    "positive_days_20d",
    "days_since_prior_high_20d",
    "drawdown_from_prior_high_20d",
    "return_acceleration",
    "recent_amount_trend",
    "close_to_ma12",
    "close_to_ma144",
    "close_to_ma169",
    "close_to_ma288",
    "close_to_ma338",
    "close_to_ma576",
    "close_to_ma676",
    "long_ma_alignment_count",
    "ma12_above_ma144",
    "ma144_above_ma288",
    "ma288_above_ma576",
    "gap_open",
    "intraday_return",
    "market_cap_percentile",
)


def _finite_mean(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else float("nan")


def _finite_median(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if len(finite) else float("nan")


def _bootstrap_ci(
    values: np.ndarray, block_size: int, iterations: int, seed: int
) -> tuple[float, float]:
    if np.isfinite(values).sum() < block_size:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    block_count = int(np.ceil(len(values) / block_size))
    starts = rng.integers(0, len(values), size=(iterations, block_count))
    offsets = np.arange(block_size)
    indices = (starts[:, :, None] + offsets) % len(values)
    samples = values[indices.reshape(iterations, -1)[:, : len(values)]]
    counts = np.isfinite(samples).sum(axis=1)
    means = np.divide(
        np.nansum(samples, axis=1),
        counts,
        out=np.full(iterations, np.nan),
        where=counts > 0,
    )
    means = means[np.isfinite(means)]
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)


def _holm_adjust(rows: list[dict[str, object]], p_column: str) -> None:
    valid = [
        (index, float(row[p_column]))
        for index, row in enumerate(rows)
        if np.isfinite(float(row[p_column]))
    ]
    valid.sort(key=lambda item: item[1])
    adjusted = 0.0
    count = len(valid)
    for rank, (index, p_value) in enumerate(valid):
        adjusted = max(adjusted, min(1.0, (count - rank) * p_value))
        rows[index]["holm_adjusted_p"] = adjusted


def _positive_year_count(frame: pd.DataFrame, feature: str) -> int:
    years = frame["signal_date"].str[:4]
    return sum(
        _finite_mean(values[feature].to_numpy(dtype=float)) > 0
        for _, values in frame.groupby(years)
    )


def _matched_pairs(day: pd.DataFrame, caliper: float) -> tuple[pd.DataFrame, float]:
    target = day[day["target_group"].eq(GROUP_TARGET)].copy()
    control = day[day["target_group"].eq(GROUP_CONTROL)].copy()
    original_target_count = len(target)
    target = target.dropna(subset=list(MATCH_COLUMNS))
    control = control.dropna(subset=list(MATCH_COLUMNS))
    if target.empty or control.empty:
        return pd.DataFrame(), 0.0
    stacked = pd.concat([target[list(MATCH_COLUMNS)], control[list(MATCH_COLUMNS)]])
    logged = np.log1p(stacked.clip(lower=0))
    scale = logged.std(axis=0).replace(0, 1).fillna(1)
    center = logged.mean(axis=0)
    target_x = (np.log1p(target[list(MATCH_COLUMNS)].clip(lower=0)) - center) / scale
    control_x = (np.log1p(control[list(MATCH_COLUMNS)].clip(lower=0)) - center) / scale
    tree = cKDTree(control_x.to_numpy(dtype=float))
    distances, indices = tree.query(target_x.to_numpy(dtype=float), k=1)
    accepted = distances <= caliper
    if not accepted.any():
        return pd.DataFrame(), 0.0
    target = target.iloc[np.flatnonzero(accepted)].reset_index(drop=True)
    control = control.iloc[indices[accepted]].reset_index(drop=True)
    differences = target[list(FEATURES)].reset_index(drop=True) - control[
        list(FEATURES)
    ].reset_index(drop=True)
    differences["signal_date"] = target["signal_date"].to_numpy()
    return differences, float(
        accepted.sum() / original_target_count
    ) if original_target_count else 0.0


def run(
    sample_path: Path,
    output_root: Path,
    caliper: float = 0.75,
    block_size: int = 20,
    iterations: int = 2000,
    seed: int = 20261226,
) -> dict:
    columns = ["signal_date", "target_group", *MATCH_COLUMNS, *FEATURES]
    frame = pd.read_csv(sample_path, usecols=lambda column: column in set(columns))
    frame = frame[frame["target_group"].isin([GROUP_TARGET, GROUP_CONTROL])].copy()
    for column in [*MATCH_COLUMNS, *FEATURES]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    paired_daily: list[dict[str, object]] = []
    matched_daily: list[dict[str, object]] = []
    match_coverage: list[dict[str, object]] = []
    for date, day in frame.groupby("signal_date", sort=True):
        target = day[day["target_group"].eq(GROUP_TARGET)]
        control = day[day["target_group"].eq(GROUP_CONTROL)]
        if target.empty or control.empty:
            continue
        row: dict[str, object] = {
            "signal_date": date,
            "target_n": int(len(target)),
            "control_n": int(len(control)),
        }
        for feature in FEATURES:
            row[feature] = float(target[feature].mean() - control[feature].mean())
        paired_daily.append(row)
        differences, coverage = _matched_pairs(day, caliper)
        match_coverage.append(
            {
                "signal_date": date,
                "target_n": int(len(target)),
                "matched_target_coverage": coverage,
                "matched_pairs": int(len(differences)),
            }
        )
        if not differences.empty:
            matched_row: dict[str, object] = {
                "signal_date": date,
                "matched_pairs": len(differences),
            }
            matched_row.update(
                {
                    feature: _finite_mean(differences[feature].to_numpy(dtype=float))
                    for feature in FEATURES
                }
            )
            matched_daily.append(matched_row)

    paired_frame = pd.DataFrame(paired_daily).sort_values("signal_date")
    matched_frame = pd.DataFrame(matched_daily).sort_values("signal_date")
    coverage_frame = pd.DataFrame(match_coverage).sort_values("signal_date")
    paired_summary = []
    matched_summary = []
    for index, feature in enumerate(FEATURES):
        paired_values = paired_frame[feature].to_numpy(dtype=float)
        ci = _bootstrap_ci(paired_values, block_size, iterations, seed + index)
        valid_paired_values = paired_values[np.isfinite(paired_values)]
        raw_p = float(ttest_1samp(valid_paired_values, 0).pvalue)
        paired_summary.append(
            {
                "feature": feature,
                "paired_mean_daily_difference": _finite_mean(paired_values),
                "paired_median_daily_difference": _finite_median(paired_values),
                "paired_ci95_low": ci[0],
                "paired_ci95_high": ci[1],
                "raw_p": raw_p,
                "holm_adjusted_p": float("nan"),
                "positive_years": _positive_year_count(paired_frame, feature),
                "years": int(paired_frame["signal_date"].str[:4].nunique()),
            }
        )
        if feature not in matched_frame:
            continue
        matched_values = matched_frame[feature].to_numpy(dtype=float)
        matched_ci = _bootstrap_ci(matched_values, block_size, iterations, seed + 1000 + index)
        valid_matched_values = matched_values[np.isfinite(matched_values)]
        raw_p = float(ttest_1samp(valid_matched_values, 0).pvalue)
        matched_summary.append(
            {
                "feature": feature,
                "matched_mean_daily_difference": _finite_mean(matched_values),
                "matched_median_daily_difference": _finite_median(matched_values),
                "matched_ci95_low": matched_ci[0],
                "matched_ci95_high": matched_ci[1],
                "raw_p": raw_p,
                "holm_adjusted_p": float("nan"),
                "positive_years": _positive_year_count(matched_frame, feature),
                "years": int(matched_frame["signal_date"].str[:4].nunique()),
            }
        )

    _holm_adjust(paired_summary, "raw_p")
    _holm_adjust(matched_summary, "raw_p")

    output_root.mkdir(parents=True, exist_ok=True)
    paired_frame.to_csv(output_root / "date_paired_daily.csv", index=False)
    matched_frame.to_csv(output_root / "matched_daily.csv", index=False)
    coverage_frame.to_csv(output_root / "matching_coverage_daily.csv", index=False)
    pd.DataFrame(paired_summary).to_csv(output_root / "date_paired_summary.csv", index=False)
    pd.DataFrame(matched_summary).to_csv(output_root / "matched_summary.csv", index=False)
    annual_rows = []
    for year, values in paired_frame.assign(year=paired_frame.signal_date.str[:4]).groupby("year"):
        for feature in FEATURES:
            annual_rows.append(
                {
                    "year": year,
                    "feature": feature,
                    "mean_date_paired_difference": _finite_mean(
                        values[feature].to_numpy(dtype=float)
                    ),
                    "median_date_paired_difference": _finite_median(
                        values[feature].to_numpy(dtype=float)
                    ),
                    "positive_days": int((values[feature] > 0).sum()),
                    "days": int(len(values)),
                }
            )
    pd.DataFrame(annual_rows).to_csv(output_root / "date_paired_annual.csv", index=False)
    paired_table = (
        pd.DataFrame(paired_summary)
        .sort_values("holm_adjusted_p")
        .to_html(index=False, float_format=lambda value: f"{value:.6g}")
    )
    matched_table = (
        pd.DataFrame(matched_summary)
        .sort_values("holm_adjusted_p")
        .to_html(index=False, float_format=lambda value: f"{value:.6g}")
    )
    annual_table = pd.DataFrame(annual_rows).to_html(
        index=False, float_format=lambda value: f"{value:.6g}"
    )
    summary = {
        "analysis": "N12 residual target versus residual non-target",
        "date_paired_days": int(len(paired_frame)),
        "matched_days": int(len(matched_frame)),
        "mean_target_match_coverage": float(coverage_frame["matched_target_coverage"].mean()),
        "median_target_match_coverage": float(coverage_frame["matched_target_coverage"].median()),
        "matching_controls": list(MATCH_COLUMNS),
        "caliper": caliper,
        "bootstrap": {
            "method": "circular moving block",
            "block_trading_days": block_size,
            "iterations": iterations,
            "seed": seed,
        },
    }
    (output_root / "paired_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = f"""<!doctype html><meta charset='utf-8'><title>N-12 日期配对残差特征分析</title>
<h1>现有召回漏选目标与漏选非目标</h1>
<p>先在同一信号日内比较两组，再按当日股价、ADV20 和总市值做最近邻匹配。匹配允许有放回，同一漏选非目标可能被多个漏选目标复用。距离 caliper={caliper}，平均目标匹配覆盖率={summary["mean_target_match_coverage"]:.1%}，约 {1 - summary["mean_target_match_coverage"]:.1%} 的漏选目标未匹配。</p>
<p>匹配尚未控制行业和证券状态，结论仅适用于可匹配样本。卡尺和特征组合须在下一阶段预先冻结。</p>
<p>置信区间使用 {block_size} 个交易日循环区块 bootstrap。表中还提供日期配对 t 检验和 Holm 校正。特征筛选仍属探索性诊断，未形成正式策略。</p>
<h2>同日配对差异</h2>{paired_table}
<h2>匹配后的差异</h2>{matched_table}
<h2>按年份拆分</h2>{annual_table}
"""
    (output_root / "report.html").write_text(report, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--caliper", type=float, default=0.75)
    parser.add_argument("--block-size", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261226)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.sample,
                args.output_root,
                args.caliper,
                args.block_size,
                args.iterations,
                args.seed,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
