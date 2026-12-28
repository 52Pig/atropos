"""Diagnose v2 targets missed by the frozen six-route recall baseline."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd


BASELINE_ROUTES = (
    "momentum_60_skip_1",
    "intraday_price_elasticity_ols",
    "r10_trend_band",
    "r22_v03_f010_percentile",
    "r22_v03_f008_reverse",
    "r21_other_months_excluding_same_month",
    "n12_h1_range_expansion",
)


def _holdings(root: Path) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    for path in sorted(root.glob("*.csv")):
        date = pd.to_datetime(path.stem, format="%Y%m%d").strftime("%Y-%m-%d")
        frame = pd.read_csv(
            path, usecols=lambda c: c in {"symbol", "side", "rank"}, dtype={"symbol": str}
        )
        if "side" in frame:
            frame = frame[frame.side.eq("long")]
        if "rank" in frame:
            frame = frame[frame["rank"].between(1, 100)]
        result[date].update(frame["symbol"].astype(str).str.zfill(6))
    return result


def _route_holdings(root: Path) -> dict[str, dict[str, set[str]]]:
    routes = {}
    for route in BASELINE_ROUTES:
        catalog_route_root = root / "routes" / route
        route_root = (
            catalog_route_root / "holdings"
            if (catalog_route_root / "holdings").is_dir()
            else root / route
        )
        if not route_root.is_dir():
            raise FileNotFoundError(f"missing baseline route: {route_root}")
        routes[route] = _holdings(route_root)
    return routes


def _summary_rows(rows: list[dict[str, object]], keys: list[str]) -> list[dict[str, object]]:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return []
    grouped = frame.groupby(keys, dropna=False)
    output = []
    for group, values in grouped:
        if not isinstance(group, tuple):
            group = (group,)
        row = dict(zip(keys, group))
        row.update(
            {
                "days": int(values["signal_date"].nunique()),
                "rows": int(len(values)),
                "mean_forward_return_5d": float(values["forward_return_5d"].mean()),
                "median_forward_return_5d": float(values["forward_return_5d"].median()),
                "mean_signal_close": float(values["signal_close"].mean()),
                "mean_adv20": float(values["adv20"].mean()),
            }
        )
        output.append(row)
    return output


def _enrich_market_features(
    target_frame: pd.DataFrame,
    market_root: Path,
    fundamentals_root: Path,
    start: str,
    end: str,
) -> pd.DataFrame:
    target_frame = target_frame.copy()
    target_frame["signal_date"] = pd.to_datetime(target_frame["signal_date"])
    target_pairs = target_frame[["signal_date", "symbol"]].drop_duplicates()
    feature_rows = []
    for symbol in target_pairs["symbol"].unique():
        path = market_root / f"{symbol}.csv"
        if not path.exists():
            continue
        bars = pd.read_csv(path)
        bars["date"] = pd.to_datetime(bars["date"])
        bars = bars.sort_values("date")
        bars = bars[
            (bars["date"] >= pd.Timestamp(start) - pd.Timedelta(days=120)) & (bars["date"] <= end)
        ]
        if bars.empty:
            continue
        adj_close = bars["close"] * bars["adj_factor"]
        returns = adj_close.pct_change()
        bars["return_1d"] = returns
        bars["return_5d"] = adj_close.pct_change(5)
        bars["return_20d"] = adj_close.pct_change(20)
        bars["return_60d"] = adj_close.pct_change(60)
        bars["volatility_20d"] = returns.rolling(20, min_periods=20).std()
        bars["amplitude"] = (bars["high"] - bars["low"]) / bars["prev_close"].replace(0, pd.NA)
        bars["close_location"] = (bars["close"] - bars["low"]) / (
            bars["high"] - bars["low"]
        ).replace(0, pd.NA)
        baseline_amount = bars["amount"].shift(1).rolling(20, min_periods=20).median()
        bars["amount_median_ratio_20d"] = bars["amount"] / baseline_amount.replace(0, pd.NA)
        baseline_volume = bars["volume"].shift(1).rolling(20, min_periods=20).median()
        bars["volume_median_ratio_20d"] = bars["volume"] / baseline_volume.replace(0, pd.NA)
        prior_high = bars["high"].shift(1).rolling(20, min_periods=20).max()
        prior_low = bars["low"].shift(1).rolling(20, min_periods=20).min()
        bars["distance_to_prior_high_20d"] = bars["close"] / prior_high - 1
        bars["distance_to_prior_low_20d"] = bars["close"] / prior_low - 1
        prior_high_60 = bars["high"].shift(1).rolling(60, min_periods=60).max()
        prior_low_60 = bars["low"].shift(1).rolling(60, min_periods=60).min()
        bars["distance_to_prior_high_60d"] = bars["close"] / prior_high_60 - 1
        bars["distance_to_prior_low_60d"] = bars["close"] / prior_low_60 - 1
        bars["range_width_20d"] = prior_high / prior_low - 1
        bars["range_width_60d"] = prior_high_60 / prior_low_60 - 1
        bars["body_ratio"] = (bars["close"] - bars["open"]).abs() / (
            bars["high"] - bars["low"]
        ).replace(0, pd.NA)
        bars["upper_shadow_ratio"] = (bars["high"] - bars[["open", "close"]].max(axis=1)) / (
            bars["high"] - bars["low"]
        ).replace(0, pd.NA)
        bars["lower_shadow_ratio"] = (bars[["open", "close"]].min(axis=1) - bars["low"]) / (
            bars["high"] - bars["low"]
        ).replace(0, pd.NA)
        bars["small_range_days_10d"] = (bars["amplitude"] < 0.03).rolling(10, min_periods=10).sum()
        bars["volatility_10d"] = returns.rolling(10, min_periods=10).std()
        bars["compression_ratio_10_20"] = bars["volatility_10d"] / bars["volatility_20d"]
        bars["positive_days_10d"] = (returns > 0).rolling(10, min_periods=10).sum()
        bars["positive_days_20d"] = (returns > 0).rolling(20, min_periods=20).sum()
        rolling_high_20 = bars["high"].shift(1).rolling(20, min_periods=20).max()
        bars["days_since_prior_high_20d"] = (
            (bars["close"] < rolling_high_20).rolling(20, min_periods=20).sum()
        )
        rolling_peak_20 = adj_close.shift(1).rolling(20, min_periods=20).max()
        bars["drawdown_from_prior_high_20d"] = (
            bars["close"] * bars["adj_factor"] / rolling_peak_20 - 1
        )
        bars["return_acceleration"] = bars["return_5d"] - bars["return_20d"] / 4
        recent_amount = bars["amount"].shift(1).rolling(5, min_periods=5).median()
        prior_amount = bars["amount"].shift(6).rolling(20, min_periods=20).median()
        bars["recent_amount_trend"] = recent_amount / prior_amount.replace(0, pd.NA)
        long_windows = (12, 144, 169, 288, 338, 576, 676)
        long_ma_columns = []
        for window in long_windows:
            column = f"ma{window}"
            bars[column] = adj_close.rolling(window, min_periods=window).mean()
            bars[f"close_to_ma{window}"] = adj_close / bars[column] - 1
            long_ma_columns.append(f"close_to_ma{window}")
        bars["long_ma_alignment_count"] = sum(
            (bars[column] > 0).astype("float64") for column in long_ma_columns
        )
        bars["ma12_above_ma144"] = bars["ma12"] / bars["ma144"] - 1
        bars["ma144_above_ma288"] = bars["ma144"] / bars["ma288"] - 1
        bars["ma288_above_ma576"] = bars["ma288"] / bars["ma576"] - 1
        bars["gap_open"] = bars["open"] / bars["prev_close"].replace(0, pd.NA) - 1
        bars["intraday_return"] = bars["close"] / bars["open"].replace(0, pd.NA) - 1
        wanted_dates = set(target_pairs.loc[target_pairs["symbol"].eq(symbol), "signal_date"])
        selected = bars[bars["date"].isin(wanted_dates)].copy()
        selected["symbol"] = symbol
        selected = selected.rename(columns={"date": "signal_date"})
        feature_rows.append(
            selected[
                [
                    "signal_date",
                    "symbol",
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
                ]
            ]
        )
    features = pd.concat(feature_rows, ignore_index=True) if feature_rows else pd.DataFrame()
    if features.empty:
        return target_frame
    target_frame = target_frame.merge(features, on=["signal_date", "symbol"], how="left")
    fundamentals = []
    for date in sorted(target_frame["signal_date"].dt.strftime("%Y%m%d").unique()):
        path = fundamentals_root / f"{date}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path, usecols=["symbol", "date", "market_cap"])
        frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)
        frame = frame[frame["symbol"].isin(set(target_frame["symbol"]))]
        if not frame.empty:
            fundamentals.append(frame)
    if fundamentals:
        market_caps = pd.concat(fundamentals, ignore_index=True)
        market_caps["date"] = pd.to_datetime(market_caps["date"])
        market_caps = market_caps.rename(columns={"date": "signal_date"})
        target_frame = target_frame.merge(market_caps, on=["signal_date", "symbol"], how="left")
        target_frame["market_cap_percentile"] = target_frame.groupby("signal_date")[
            "market_cap"
        ].rank(pct=True)
    return target_frame


def run(
    labels_root: Path,
    baseline_root: Path,
    output_root: Path,
    start: str,
    end: str,
    market_root: Path | None = None,
    fundamentals_root: Path | None = None,
) -> dict:
    route_data = _route_holdings(baseline_root)
    dates = sorted(set().union(*(set(data) for data in route_data.values())))
    dates = [date for date in dates if start <= date <= end]
    if not dates:
        raise ValueError("no baseline dates in requested period")

    daily: list[dict[str, object]] = []
    group_daily: list[dict[str, object]] = []
    four_group_samples: list[pd.DataFrame] = []
    sampling_rows: list[dict[str, object]] = []
    target_rows: list[dict[str, object]] = []
    target_feature_rows: list[dict[str, object]] = []
    overlap_rows: list[dict[str, object]] = []
    manifest = labels_root.parent / "manifest.json"
    aliases = (
        json.loads(manifest.read_text(encoding="utf-8-sig")).get("symbol_aliases", {})
        if manifest.exists()
        else {}
    )
    for month_path in sorted(labels_root.glob("*.csv")):
        frame = pd.read_csv(
            month_path, dtype={"symbol": str, "recall_target": str, "security_id": str}
        )
        frame["symbol"] = frame["symbol"].str.zfill(6)
        frame = frame[frame["signal_date"].between(start, end)]
        frame = frame[frame["label_status"].eq("valid")]
        if frame.empty:
            continue
        if "security_id" not in frame:
            frame["security_id"] = frame["symbol"]
        frame["security_id"] = frame["security_id"].fillna(frame["symbol"])
        for date, day in frame.groupby("signal_date", sort=True):
            if date not in dates:
                continue
            route_sets = {
                route: {aliases.get(s, s) for s in route_data[route].get(date, set())}
                for route in BASELINE_ROUTES
            }
            baseline = set().union(*route_sets.values())
            targets = day.loc[day["recall_target"].str.lower().eq("true")].copy()
            residual = targets[~targets["security_id"].isin(baseline)].copy()
            recalled = targets[targets["security_id"].isin(baseline)].copy()
            residual_non_target = day[
                ~day["security_id"].isin(baseline) & ~day["recall_target"].str.lower().eq("true")
            ]
            group_frames = {
                "full_evaluation_pool": day,
                "baseline_recalled_target": recalled,
                "residual_target": residual,
                "residual_non_target": residual_non_target,
            }
            for group_name, group_frame in group_frames.items():
                seed = int(
                    hashlib.sha256(f"{date}|{group_name}".encode("utf-8")).hexdigest()[:8],
                    16,
                )
                sample_size = min(200, len(group_frame))
                sample = (
                    group_frame[
                        ["signal_date", "symbol", "forward_return_5d", "signal_close", "adv20"]
                    ]
                    .sample(n=sample_size, random_state=seed)
                    .copy()
                )
                sample["target_group"] = group_name
                four_group_samples.append(sample)
                sampling_rows.append(
                    {
                        "signal_date": date,
                        "target_group": group_name,
                        "population_rows": int(len(group_frame)),
                        "sampled_rows": int(sample_size),
                        "sampling_rate": float(sample_size / len(group_frame))
                        if len(group_frame)
                        else None,
                        "sample_seed": seed,
                    }
                )
            group_daily.append(
                {
                    "signal_date": date,
                    "full_evaluation_pool": int(len(day)),
                    "baseline_recalled_target": int(len(recalled)),
                    "residual_target": int(len(residual)),
                    "residual_non_target": int(len(residual_non_target)),
                }
            )
            recalled["target_group"] = "baseline_recalled_target"
            residual["target_group"] = "residual_target"
            target_feature_rows.extend(recalled.to_dict("records"))
            target_feature_rows.extend(residual.to_dict("records"))
            target_rows.extend(residual.to_dict("records"))
            daily.append(
                {
                    "signal_date": date,
                    "target_count": int(len(targets)),
                    "baseline_count": int(len(baseline)),
                    "baseline_target_hits": int(len(targets) - len(residual)),
                    "residual_target_count": int(len(residual)),
                    "residual_rate": float(len(residual) / len(targets)) if len(targets) else None,
                }
            )
            for route in BASELINE_ROUTES:
                overlap_rows.append(
                    {
                        "signal_date": date,
                        "route": route,
                        "target_count": int(len(targets)),
                        "route_target_hits": int(
                            targets["security_id"].isin(route_sets[route]).sum()
                        ),
                        "residual_after_route": int(
                            (~targets["security_id"].isin(route_sets[route])).sum()
                        ),
                    }
                )

    daily_frame = pd.DataFrame(daily).sort_values("signal_date")
    group_daily_frame = pd.DataFrame(group_daily).sort_values("signal_date")
    four_group_frame = pd.concat(four_group_samples, ignore_index=True)
    sampling_frame = pd.DataFrame(sampling_rows)
    residual_frame = pd.DataFrame(target_rows)
    overlap_frame = pd.DataFrame(overlap_rows)
    if residual_frame.empty:
        raise ValueError("no residual targets found")
    residual_frame["year"] = residual_frame["signal_date"].str[:4]
    residual_frame["return_bucket"] = pd.cut(
        pd.to_numeric(residual_frame["forward_return_5d"], errors="coerce"),
        bins=[0.03, 0.10, 0.20, 0.30, float("inf")],
        labels=["3%-10%", "10%-20%", "20%-30%", ">30%"],
        right=False,
    )
    residual_frame["adv20"] = pd.to_numeric(residual_frame["adv20"], errors="coerce")
    residual_frame["signal_close"] = pd.to_numeric(residual_frame["signal_close"], errors="coerce")
    buckets = _summary_rows(residual_frame.to_dict("records"), ["return_bucket"])
    target_feature_frame = pd.DataFrame(target_feature_rows)
    target_feature_frame["forward_return_5d"] = pd.to_numeric(
        target_feature_frame["forward_return_5d"], errors="coerce"
    )
    target_feature_frame["signal_close"] = pd.to_numeric(
        target_feature_frame["signal_close"], errors="coerce"
    )
    target_feature_frame["adv20"] = pd.to_numeric(target_feature_frame["adv20"], errors="coerce")
    if market_root and fundamentals_root:
        target_feature_frame = _enrich_market_features(
            target_feature_frame, market_root, fundamentals_root, start, end
        )
    feature_summary = _summary_rows(target_feature_frame.to_dict("records"), ["target_group"])
    detailed_features = [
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
        "market_cap",
        "market_cap_percentile",
    ]
    available_features = [
        column for column in detailed_features if column in target_feature_frame.columns
    ]
    feature_comparison = target_feature_frame.groupby("target_group")[available_features].agg(
        ["count", "mean", "median"]
    )
    if market_root and fundamentals_root:
        four_group_feature_frame = _enrich_market_features(
            four_group_frame, market_root, fundamentals_root, start, end
        )
    else:
        four_group_feature_frame = four_group_frame
    four_group_available_features = [
        column for column in available_features if column in four_group_feature_frame.columns
    ]
    four_group_feature_comparison = four_group_feature_frame.groupby("target_group")[
        four_group_available_features
    ].agg(["count", "mean", "median"])
    findings = [
        {
            "id": "F01",
            "name": "当前七路仍有未覆盖目标",
            "evidence": (
                f"{len(daily_frame)} 个评价日，平均每日目标 {daily_frame['target_count'].mean():.2f} 只，"
                f"平均漏选 {daily_frame['residual_target_count'].mean():.2f} 只，"
                f"平均漏选率 {daily_frame['residual_rate'].mean():.2%}"
            ),
            "status": "observed",
        },
        {
            "id": "F02",
            "name": "漏选目标覆盖按年度统计",
            "evidence": "逐年漏选目标数量与漏选率见年度残差表",
            "status": "observed",
        },
        {
            "id": "F03",
            "name": "正式路由分别贡献目标命中",
            "evidence": f"已分别统计 {len(BASELINE_ROUTES)} 路正式基线的命中及剩余目标",
            "status": "observed",
        },
    ]
    daily_frame["year"] = daily_frame["signal_date"].str[:4]
    annual_daily = (
        daily_frame.groupby("year", as_index=False)
        .agg(
            days=("signal_date", "nunique"),
            mean_target_count=("target_count", "mean"),
            mean_residual_count=("residual_target_count", "mean"),
            mean_residual_rate=("residual_rate", "mean"),
            residual_days=("residual_target_count", lambda values: int((values > 0).sum())),
        )
        .to_dict("records")
    )

    output_root.mkdir(parents=True, exist_ok=True)
    daily_frame.to_csv(output_root / "residual_daily.csv", index=False)
    group_daily_frame.to_csv(output_root / "four_group_daily.csv", index=False)
    four_group_frame.to_csv(output_root / "four_group_feature_sample.csv", index=False)
    four_group_summary = _summary_rows(four_group_frame.to_dict("records"), ["target_group"])
    pd.DataFrame(four_group_summary).to_csv(
        output_root / "four_group_feature_summary.csv", index=False
    )
    sampling_frame.to_csv(output_root / "four_group_sampling_daily.csv", index=False)
    sampling_summary = sampling_frame.groupby("target_group", as_index=False).agg(
        population_rows=("population_rows", "sum"),
        sampled_rows=("sampled_rows", "sum"),
        days=("signal_date", "nunique"),
    )
    sampling_summary["sampling_rate"] = (
        sampling_summary["sampled_rows"] / sampling_summary["population_rows"]
    )
    sampling_summary.to_csv(output_root / "four_group_sampling_summary.csv", index=False)
    residual_frame.to_csv(output_root / "residual_targets.csv", index=False)
    target_feature_frame.to_csv(output_root / "target_feature_rows.csv", index=False)
    target_feature_frame.describe(include="all").transpose().to_csv(
        output_root / "feature_describe.csv"
    )
    feature_comparison.to_csv(output_root / "feature_comparison.csv")
    four_group_feature_frame.to_csv(
        output_root / "four_group_feature_sample_enriched.csv", index=False
    )
    four_group_feature_comparison.to_csv(output_root / "four_group_feature_comparison.csv")
    overlap_frame.to_csv(output_root / "residual_route_overlap.csv", index=False)
    (output_root / "annual_residual.csv").write_text(
        pd.DataFrame(annual_daily).to_csv(index=False), encoding="utf-8"
    )
    (output_root / "residual_return_buckets.csv").write_text(
        pd.DataFrame(buckets).to_csv(index=False), encoding="utf-8"
    )
    (output_root / "target_feature_summary.csv").write_text(
        pd.DataFrame(feature_summary).to_csv(index=False), encoding="utf-8"
    )
    summary = {
        "period": {"start": start, "end": end},
        "baseline_routes": list(BASELINE_ROUTES),
        "signal_days": int(len(daily_frame)),
        "target_days_with_labels": int(daily_frame["target_count"].gt(0).sum()),
        "mean_targets_per_day": float(daily_frame["target_count"].mean()),
        "mean_residual_targets_per_day": float(daily_frame["residual_target_count"].mean()),
        "mean_residual_rate": float(daily_frame["residual_rate"].mean()),
        "residual_target_rows": int(len(residual_frame)),
        "residual_days": int(daily_frame["residual_target_count"].gt(0).sum()),
        "mean_residual_forward_return_5d": float(residual_frame["forward_return_5d"].mean()),
        "median_residual_forward_return_5d": float(residual_frame["forward_return_5d"].median()),
        "target_feature_summary": feature_summary,
        "four_group_feature_summary": four_group_summary,
        "feature_findings": findings,
        "annual": annual_daily,
        "route_overlap": [
            {
                "route": route,
                "mean_target_hits": float(values["route_target_hits"].mean()),
                "mean_residual_after_route": float(values["residual_after_route"].mean()),
            }
            for route, values in overlap_frame.groupby("route")
        ],
    }
    (output_root / "manifest.json").write_text(
        json.dumps(
            {
                "analysis": "n12_recall_residual_analysis",
                "dataset_version": "v2",
                "baseline_routes": list(BASELINE_ROUTES),
                "period": {"start": start, "end": end},
                "label_assisted_diagnostic": True,
                "candidate_generation": False,
                "four_group_sampling": {
                    "method": "stratified by signal_date and group, deterministic SHA-256-derived seed",
                    "maximum_per_date_group": 200,
                    "summary": sampling_summary.to_dict("records"),
                },
                "summary": summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    rows = [
        ("指标", "结果"),
        ("评价日", f"{summary['signal_days']:,}"),
        ("日均目标数", f"{summary['mean_targets_per_day']:.2f}"),
        ("日均残差目标数", f"{summary['mean_residual_targets_per_day']:.2f}"),
        ("平均残差率", f"{summary['mean_residual_rate']:.2%}"),
        ("残差目标五日平均收益", f"{summary['mean_residual_forward_return_5d']:.2%}"),
        ("残差目标五日收益中位数", f"{summary['median_residual_forward_return_5d']:.2%}"),
    ]
    table = (
        "<table><tr>" + "".join(f"<th>{html.escape(str(cell))}</th>" for cell in rows[0]) + "</tr>"
    )
    table += (
        "".join(
            "<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>"
            for row in rows[1:]
        )
        + "</table>"
    )
    feature_table = feature_comparison.to_html(
        index=False, float_format=lambda value: f"{value:.6g}"
    )
    four_group_feature_table = four_group_feature_comparison.to_html(
        index=False, float_format=lambda value: f"{value:.6g}"
    )
    sampling_table = sampling_summary.to_html(
        index=False, float_format=lambda value: f"{value:.6g}"
    )
    findings_html = (
        "<ol>"
        + "".join(
            f"<li><strong>{html.escape(item['id'])} {html.escape(item['name'])}</strong>："
            f"{html.escape(item['evidence'])}（{html.escape(item['status'])}）</li>"
            for item in findings
        )
        + "</ol>"
    )
    report = f"""<!doctype html><meta charset='utf-8'><title>Current published baseline residual diagnosis</title>
<h1>当前七路正式基线漏选目标诊断</h1>
<p>“漏选目标”指 v2 中 recall_target=true、但未进入当前七路独立冻结路由任一路由的股票。基线文件先冻结，之后才关联 v2 标签。本报告是标签辅助诊断，不是候选策略回测。</p>{table}
<h2>目标组特征摘要</h2>{feature_table}
<h2>四组样本特征对照</h2>{four_group_feature_table}
<h2>四组抽样覆盖</h2>{sampling_table}
<h2>编号化特征发现</h2>{findings_html}
<h2>年度残差</h2><pre>{html.escape(pd.DataFrame(annual_daily).to_string(index=False))}</pre>
<h2>基线通路覆盖</h2><pre>{html.escape(pd.DataFrame(summary["route_overlap"]).to_string(index=False))}</pre>
"""
    (output_root / "report.html").write_text(report, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--market-root", type=Path)
    parser.add_argument("--fundamentals-root", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.labels_root,
                args.baseline_root,
                args.output_root,
                args.start,
                args.end,
                args.market_root,
                args.fundamentals_root,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
