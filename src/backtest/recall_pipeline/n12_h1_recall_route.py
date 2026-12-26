"""Freeze and evaluate the N-12 H1 range-expansion recall route."""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timezone
import hashlib
import inspect
import json
import bisect
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from .multi_route_metrics import compute as compute_multi_route_report
from .r21_same_month_limit_up import _load_listing_dates, _load_st_timeline, _st_status_on


ROUTE = "n12_h1_range_expansion"
ROUTE_VERSION = "1.0.0-research"
BASELINE_ROUTES = (
    "momentum_60_skip_1",
    "intraday_price_elasticity_ols",
    "r10_trend_band",
    "r22_v03_f010_percentile",
    "r22_v03_f008_reverse",
    "r21_other_months_excluding_same_month",
)
BAR_COLUMNS = ("date", "high", "low", "close", "volume", "adj_factor", "prev_close")
COMPONENTS = (
    "range_width_20d",
    "range_width_60d",
    "volatility_20d",
    "amplitude",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _features(bars: pd.DataFrame) -> pd.DataFrame:
    bars = bars.sort_values("date", kind="mergesort").copy()
    bars["date"] = pd.to_datetime(bars["date"], errors="raise")
    if bars["date"].duplicated().any():
        raise ValueError("duplicate daily bars")
    numeric = ["high", "low", "close", "volume", "adj_factor", "prev_close"]
    for column in numeric:
        bars[column] = pd.to_numeric(bars[column], errors="coerce")
    adjusted_close = bars["close"] * bars["adj_factor"]
    returns = adjusted_close.pct_change()
    prior_high_20 = bars["high"].shift(1).rolling(20, min_periods=20).max()
    prior_low_20 = bars["low"].shift(1).rolling(20, min_periods=20).min()
    prior_high_60 = bars["high"].shift(1).rolling(60, min_periods=60).max()
    prior_low_60 = bars["low"].shift(1).rolling(60, min_periods=60).min()
    return pd.DataFrame(
        {
            "date": bars["date"],
            "volume": bars["volume"],
            "range_width_20d": prior_high_20 / prior_low_20 - 1,
            "range_width_60d": prior_high_60 / prior_low_60 - 1,
            "volatility_20d": returns.rolling(20, min_periods=20).std(),
            "amplitude": (bars["high"] - bars["low"])
            / bars["prev_close"].where(bars["prev_close"] > 0),
        }
    )


def _rank_day(rows: list[dict[str, object]], top_k: int) -> list[dict[str, object]]:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return []
    for component in COMPONENTS:
        frame[component] = pd.to_numeric(frame[component], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=list(COMPONENTS)).copy()
    if frame.empty:
        return []
    for component in COMPONENTS:
        frame[f"pct_{component}"] = frame[component].rank(method="average", pct=True)
    score_columns = [f"pct_{component}" for component in COMPONENTS]
    frame["score"] = frame[score_columns].mean(axis=1)
    frame = frame.sort_values(["score", "symbol"], ascending=[False, True], kind="mergesort")
    return frame[["symbol", "score"]].head(top_k).to_dict("records")


def _candidate_logic_sha256() -> str:
    source = "\n".join(inspect.getsource(function) for function in (_features, _rank_day))
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _write_holdings(path: Path, day: date, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "date",
                "symbol",
                "factor",
                "factor_status",
                "factor_version",
                "score",
                "rank",
                "side",
            ],
        )
        writer.writeheader()
        for rank, row in enumerate(rows, 1):
            writer.writerow(
                {
                    "date": day.isoformat(),
                    "symbol": row["symbol"],
                    "factor": ROUTE,
                    "factor_status": "exploratory",
                    "factor_version": ROUTE_VERSION,
                    "score": f"{float(row['score']):.12g}",
                    "rank": rank,
                    "side": "long",
                }
            )


def _copy_baseline(source_root: Path, recall_root: Path, dates: list[date]) -> list[Path]:
    source = source_root / "recall" / "holdings"
    copied = []
    for route in BASELINE_ROUTES:
        for day in dates:
            source_file = source / route / f"{day:%Y%m%d}.csv"
            if not source_file.is_file():
                raise FileNotFoundError(f"missing baseline holding: {source_file}")
            target = recall_root / "holdings" / route / source_file.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_file, target)
            copied.append(target)
    return copied


def run(
    market_root: Path,
    baseline_root: Path,
    dataset_root: Path,
    output_root: Path,
    start: date,
    end: date,
    *,
    status_path: Path,
    listing_root: Path,
    calendar_path: Path,
    top_k: int = 100,
    timeout_seconds: float = 10800,
) -> Path:
    if end < start or not 1 <= top_k <= 500 or timeout_seconds <= 0:
        raise ValueError("invalid date range, top_k, or timeout")
    (
        market_root,
        baseline_root,
        dataset_root,
        output_root,
        status_path,
        listing_root,
        calendar_path,
    ) = map(
        Path.resolve,
        (
            market_root,
            baseline_root,
            dataset_root,
            output_root,
            status_path,
            listing_root,
            calendar_path,
        ),
    )
    from .r21_same_month_limit_up import _load_trading_calendar

    calendar = _load_trading_calendar(calendar_path)
    listing_dates, listing_fingerprints = _load_listing_dates(listing_root)
    st_timeline, st_fingerprint = _load_st_timeline(status_path)
    calendar_index = {day: index for index, day in enumerate(calendar)}
    market_files = sorted(market_root.glob("*.csv"))
    if not market_files:
        raise FileNotFoundError(f"no daily market CSV files in {market_root}")

    config = {
        "strategy": "N-12 H1 range expansion",
        "route": ROUTE,
        "version": ROUTE_VERSION,
        "period": {"start": start.isoformat(), "end": end.isoformat()},
        "components": list(COMPONENTS),
        "formula": "equal-weight mean of same-day cross-sectional average-tie percentiles",
        "range_price_basis": "unadjusted daily high and low, prior 20/60 observed bars, excluding signal day",
        "volatility_price_basis": "close multiplied by same-row adj_factor, 20 daily returns including signal day",
        "amplitude_price_basis": "(high-low)/prev_close on signal day, unadjusted OHLC fields",
        "missing_rule": "all four components must be finite; no imputation",
        "universe_rule": "v2-aligned signal-date universe before H1 ranking; no baseline exclusion",
        "universe_filters": [
            "PIT ST status must be known and false",
            "signal-date volume must be positive",
            "at least 20 exchange sessions since listing",
        ],
        "tie_rule": "descending score, then ascending six-character symbol",
        "top_k": top_k,
        "merged_cap": 500,
        "labels_used_for_candidate_generation": False,
        "baseline_outputs_used_for_candidate_generation": False,
        "candidate_rule": "top K from full daily-bar cross-section; do not refill from labels or baseline overlap",
        "evaluation_period_role": "2021-2025 was used for hypothesis discovery; this route evaluation is exploratory and not independent validation",
    }
    run_id = f"n12_h1_{start:%Y%m%d}_{end:%Y%m%d}_{hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]}"
    final_root = output_root / run_id
    if final_root.exists():
        raise FileExistsError(final_root)
    recall_root = final_root / "recall"
    recall_root.mkdir(parents=True)
    daily: dict[date, list[dict[str, object]]] = {}
    market_records = []
    rejection_counts: dict[str, int] = {}
    daily_rejections: dict[date, dict[str, int]] = {}
    started = time.monotonic()
    deadline = started + timeout_seconds
    for index, path in enumerate(market_files, 1):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"H1 scan exceeded {timeout_seconds} seconds")
        symbol = path.stem
        if len(symbol) != 6 or not symbol.isdigit():
            continue
        bars = pd.read_csv(path, usecols=lambda column: column in BAR_COLUMNS, dtype={"date": str})
        missing = set(BAR_COLUMNS) - set(bars.columns)
        if missing:
            raise ValueError(f"{path} missing fields: {sorted(missing)}")
        bars = bars[
            bars["date"].between(
                (start.replace(year=max(1900, start.year - 2))).isoformat(), end.isoformat()
            )
        ]
        if bars.empty:
            continue
        feature_frame = _features(bars)
        feature_frame["date"] = feature_frame["date"].dt.date
        for day in set(feature_frame["date"]):
            if not start <= day <= end:
                continue
            row = feature_frame.loc[feature_frame["date"].eq(day)].iloc[-1]
            st_status = _st_status_on(st_timeline, symbol, day)
            listed = listing_dates.get(symbol)
            first_session = bisect.bisect_left(calendar, listed) if listed is not None else None
            session_index = calendar_index.get(day)
            age = (
                session_index - first_session
                if session_index is not None and first_session is not None
                else None
            )
            reject_reason = None
            if st_status is None:
                reject_reason = "unknown_st_status"
            elif st_status:
                reject_reason = "st"
            elif not np.isfinite(float(row["volume"])) or float(row["volume"]) <= 0:
                reject_reason = "zero_volume"
            elif age is None or age < 20:
                reject_reason = "young_or_unknown_listing_age"
            if reject_reason:
                rejection_counts[reject_reason] = rejection_counts.get(reject_reason, 0) + 1
                day_rejections = daily_rejections.setdefault(day, {})
                day_rejections[reject_reason] = day_rejections.get(reject_reason, 0) + 1
                continue
            daily.setdefault(day, []).append(
                {"symbol": symbol, **{name: row[name] for name in COMPONENTS}}
            )
        market_records.append({"path": str(path), "sha256": _sha256(path)})
        if index % 500 == 0:
            print(
                f"H1 market scan {index}/{len(market_files)} files, {time.monotonic() - started:.0f}s",
                flush=True,
            )

    signal_dates = sorted(daily)
    if not signal_dates:
        raise ValueError("daily market data has no dates in the requested range")
    coverage = []
    candidate_hashes = {}
    for day in signal_dates:
        ranked = _rank_day(daily[day], top_k)
        candidate_path = recall_root / "holdings" / ROUTE / f"{day:%Y%m%d}.csv"
        _write_holdings(candidate_path, day, ranked)
        candidate_hashes[candidate_path.name] = _sha256(candidate_path)
        valid_count = sum(
            all(pd.notna(item[name]) and np.isfinite(float(item[name])) for name in COMPONENTS)
            for item in daily[day]
        )
        coverage.append(
            {
                "signal_date": day.isoformat(),
                "daily_bar_universe": len(daily[day]),
                "valid_h1_score_count": valid_count,
                "selected_count": len(ranked),
                "fill_rate": len(ranked) / top_k,
                "rejected_stock_days": sum(daily_rejections.get(day, {}).values()),
                "rejected_reasons": json.dumps(
                    daily_rejections.get(day, {}), ensure_ascii=False, sort_keys=True
                ),
            }
        )
    with (recall_root / "coverage.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(coverage[0]))
        writer.writeheader()
        writer.writerows(coverage)
    catalog = [{"name": ROUTE, "version": ROUTE_VERSION, "status": "exploratory", "backtests": {}}]
    (recall_root / "factor_catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (recall_root / "manifest.json").write_text(
        json.dumps(
            {
                "stage": "stage1",
                "status": "complete",
                "run_id": run_id,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                **config,
                "candidate_files_frozen_before_labels": True,
                "candidate_logic_sha256": _candidate_logic_sha256(),
                "signal_days": len(signal_dates),
                "candidate_sha256": candidate_hashes,
                "candidate_count_total": sum(row["selected_count"] for row in coverage),
                "coverage_summary": {
                    "days": len(coverage),
                    "mean_daily_bar_universe": float(
                        np.mean([row["daily_bar_universe"] for row in coverage])
                    ),
                    "mean_valid_h1_score_count": float(
                        np.mean([row["valid_h1_score_count"] for row in coverage])
                    ),
                    "mean_selected_count": float(
                        np.mean([row["selected_count"] for row in coverage])
                    ),
                    "days_below_top_k": sum(row["selected_count"] < top_k for row in coverage),
                },
                "market_inputs": market_records,
                "status_path": str(status_path),
                "status_sha256": _sha256(status_path),
                "listing_reference_fingerprints": listing_fingerprints,
                "calendar_path": str(calendar_path),
                "calendar_sha256": _sha256(calendar_path),
                "universe_rejection_counts": rejection_counts,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Baseline membership is read only after the full-universe H1 candidate snapshot is frozen.
    baseline_holdings = baseline_root / "recall" / "holdings"
    date_sets = {
        route: {
            date.fromisoformat(f"{path.stem[:4]}-{path.stem[4:6]}-{path.stem[6:]}")
            for path in (baseline_holdings / route).glob("*.csv")
        }
        for route in BASELINE_ROUTES
    }
    if (
        any(not values for values in date_sets.values())
        or len({frozenset(x) for x in date_sets.values()}) != 1
    ):
        raise ValueError("baseline route dates are missing or misaligned")
    evaluation_dates = sorted(day for day in date_sets[BASELINE_ROUTES[0]] if start <= day <= end)
    candidate_dates = set(signal_dates)
    if not evaluation_dates or not set(evaluation_dates).issubset(candidate_dates):
        raise ValueError("baseline evaluation dates do not align with frozen H1 candidates")

    evaluation_root = final_root / "evaluation_input"
    evaluation_recall = evaluation_root / "recall"
    evaluation_routes = (*BASELINE_ROUTES, ROUTE)
    evaluation_hashes = {}
    for day in evaluation_dates:
        day_key = f"{day:%Y%m%d}.csv"
        source_h1 = recall_root / "holdings" / ROUTE / day_key
        target_h1 = evaluation_recall / "holdings" / ROUTE / day_key
        target_h1.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_h1, target_h1)
        evaluation_hashes[str(target_h1.relative_to(evaluation_recall))] = _sha256(target_h1)
    copied_baseline = _copy_baseline(baseline_root, evaluation_recall, evaluation_dates)
    evaluation_hashes.update(
        {str(path.relative_to(evaluation_recall)): _sha256(path) for path in copied_baseline}
    )
    evaluation_catalog = [
        {
            "name": route,
            "version": ROUTE_VERSION if route == ROUTE else "frozen-baseline",
            "status": "exploratory" if route == ROUTE else "published",
            "backtests": {},
        }
        for route in evaluation_routes
    ]
    (evaluation_recall / "factor_catalog.json").write_text(
        json.dumps(evaluation_catalog, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (evaluation_recall / "manifest.json").write_text(
        json.dumps(
            {
                "stage": "stage1",
                "status": "complete",
                "run_id": run_id,
                "signal_days": len(evaluation_dates),
                "candidate_snapshot": str(recall_root / "manifest.json"),
                "candidate_manifest_sha256": _sha256(recall_root / "manifest.json"),
                "baseline_routes": list(BASELINE_ROUTES),
                "added_routes": [ROUTE],
                "candidate_files_frozen_before_labels": True,
                "evaluation_holdings_sha256": evaluation_hashes,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    report_path = evaluate_frozen(final_root, dataset_root)
    print(f"H1 frozen candidates and evaluation complete: {report_path}", flush=True)
    return report_path


def evaluate_frozen(run_root: Path, dataset_root: Path) -> Path:
    """Evaluate an already frozen H1 snapshot without rescanning market data."""
    run_root, dataset_root = Path.resolve(run_root), Path.resolve(dataset_root)
    candidate_manifest = run_root / "recall" / "manifest.json"
    if not candidate_manifest.is_file():
        raise FileNotFoundError(candidate_manifest)
    frozen = json.loads(candidate_manifest.read_text(encoding="utf-8"))
    if not frozen.get("candidate_files_frozen_before_labels"):
        raise ValueError("H1 candidate snapshot is not frozen")
    evaluation_manifest = json.loads(
        (run_root / "evaluation_input" / "recall" / "manifest.json").read_text(encoding="utf-8")
    )
    if evaluation_manifest.get("candidate_manifest_sha256") != _sha256(candidate_manifest):
        raise ValueError("evaluation snapshot does not match the frozen H1 candidate manifest")
    report_path = compute_multi_route_report(
        run_root / "evaluation_input",
        run_root / "evaluations" / "recall_report.csv",
        cap=500,
        dataset_root=dataset_root,
        baseline_routes=BASELINE_ROUTES,
        added_routes=(ROUTE,),
        seed=20261228,
    )
    (run_root / "run_summary.json").write_text(
        json.dumps(
            {
                "run_id": frozen["run_id"],
                "status": "complete",
                "candidate_snapshot": str(candidate_manifest),
                "evaluation_report": str(report_path),
                "candidate_generation_used_labels": False,
                "evaluation_dataset_version": "v2",
                "evaluation_period_role": frozen["evaluation_period_role"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--status-path", type=Path, required=True)
    parser.add_argument("--listing-root", type=Path, required=True)
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2021, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025, 12, 31))
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--timeout-seconds", type=float, default=10800)
    parser.add_argument("--evaluate-existing", type=Path)
    args = parser.parse_args()
    if args.evaluate_existing:
        print(evaluate_frozen(args.evaluate_existing, args.dataset_root))
        return
    print(
        run(
            args.market_root,
            args.baseline_root,
            args.dataset_root,
            args.output_root,
            args.start,
            args.end,
            status_path=args.status_path,
            listing_root=args.listing_root,
            calendar_path=args.calendar,
            top_k=args.top_k,
            timeout_seconds=args.timeout_seconds,
        )
    )


if __name__ == "__main__":
    main()
