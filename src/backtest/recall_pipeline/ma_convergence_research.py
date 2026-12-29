"""Generate and evaluate preregistered R-23 daily moving-average routes."""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
import uuid

import numpy as np
import pandas as pd

from .label_evaluation import evaluate_outputs
from .multi_route_metrics import compute as compute_multi_route_report
from .storage import ArtifactManifest, fingerprint, read_git_provenance, write_csv, write_json

WINDOWS = (1, 5, 10, 20, 60, 120)
FIELDS = ("close", "volume", "amount")
BASELINE_ROUTES = ("momentum_60_skip_1", "intraday_price_elasticity_ols", "r10_trend_band")
ROUTES = (
    "r23_pcf_raw",
    "r23_pcf_cv",
    "r23_vcf_raw",
    "r23_vcf_cv",
    "r23_acf_raw",
    "r23_acf_cv",
    "r23_pvcf_raw",
    "r23_pvcf_cv",
    "r23_pvcf_cv_intersection",
)
VERSION = "0.2.0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rolling_mean(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(values) & (values > 0)
    kernel = np.ones(window, dtype=np.int32)
    counts = np.convolve(valid.astype(np.int32), kernel, mode="full")[: len(values)]
    sums = np.convolve(np.where(valid, values, 0.0), kernel, mode="full")[: len(values)]
    complete = counts == window
    result = np.full(len(values), np.nan, dtype=np.float64)
    result[complete] = sums[complete] / window
    return result, complete


def _route_scores(
    aligned: dict[str, np.ndarray], signal_positions: np.ndarray, signal_factors: np.ndarray
) -> dict[str, np.ndarray]:
    per_field: dict[str, dict[str, np.ndarray]] = {}
    for field in FIELDS:
        values = aligned[field]
        moving_averages = []
        complete = []
        for window in WINDOWS:
            average, is_complete = _rolling_mean(values, window)
            moving_averages.append(average[signal_positions])
            complete.append(is_complete[signal_positions])
        ma_matrix = np.vstack(moving_averages)
        dispersion = np.std(ma_matrix, axis=0, ddof=1)
        mean = np.mean(ma_matrix, axis=0)
        valid = np.logical_and.reduce(complete)
        valid &= np.isfinite(dispersion) & np.isfinite(mean) & (mean > 0)
        raw_dispersion = dispersion
        if field == "close":
            raw_dispersion = dispersion / signal_factors
        raw = -np.log1p(raw_dispersion)
        cv = -dispersion / mean
        raw[~valid] = np.nan
        cv[~valid] = np.nan
        per_field[field] = {"raw": raw, "cv": cv}

    return {
        "r23_pcf_raw": per_field["close"]["raw"],
        "r23_pcf_cv": per_field["close"]["cv"],
        "r23_vcf_raw": per_field["volume"]["raw"],
        "r23_vcf_cv": per_field["volume"]["cv"],
        "r23_acf_raw": per_field["amount"]["raw"],
        "r23_acf_cv": per_field["amount"]["cv"],
    }


def _add_combined_routes(score_matrices: dict[str, np.ndarray], symbols: np.ndarray) -> None:
    for version in ("raw", "cv"):
        price = score_matrices[f"r23_pcf_{version}"]
        volume = score_matrices[f"r23_vcf_{version}"]
        combined = np.full(price.shape, np.nan, dtype=np.float32)
        for day_index in range(price.shape[1]):
            valid = np.isfinite(price[:, day_index]) & np.isfinite(volume[:, day_index])
            if valid.sum() < 2:
                continue
            price_values = price[valid, day_index].astype(np.float64)
            volume_values = volume[valid, day_index].astype(np.float64)
            price_sd = float(np.std(price_values))
            volume_sd = float(np.std(volume_values))
            if price_sd <= 0 or volume_sd <= 0:
                continue
            combined[valid, day_index] = (
                (price_values - float(np.mean(price_values))) / price_sd
                + (volume_values - float(np.mean(volume_values))) / volume_sd
            ).astype(np.float32)
        score_matrices[f"r23_pvcf_{version}"] = combined

    intersection = np.full(score_matrices["r23_pcf_cv"].shape, np.nan, dtype=np.float32)
    for day_index in range(intersection.shape[1]):
        price = score_matrices["r23_pcf_cv"][:, day_index]
        volume = score_matrices["r23_vcf_cv"][:, day_index]
        price_valid = np.flatnonzero(np.isfinite(price))
        volume_valid = np.flatnonzero(np.isfinite(volume))
        if not len(price_valid) or not len(volume_valid):
            continue
        price_order = price_valid[np.lexsort((symbols[price_valid], -price[price_valid]))]
        volume_order = volume_valid[np.lexsort((symbols[volume_valid], -volume[volume_valid]))]
        price_rank = np.empty(len(symbols), dtype=np.float64)
        volume_rank = np.empty(len(symbols), dtype=np.float64)
        price_rank[price_order] = np.arange(1, len(price_order) + 1) / len(price_order)
        volume_rank[volume_order] = np.arange(1, len(volume_order) + 1) / len(volume_order)
        price_top = set(price_order[:100].tolist())
        volume_top = set(volume_order[:100].tolist())
        overlap = np.asarray(sorted(price_top & volume_top), dtype=np.int64)
        if len(overlap):
            intersection[overlap, day_index] = -(price_rank[overlap] + volume_rank[overlap])
    score_matrices["r23_pvcf_cv_intersection"] = intersection


def _write_holdings(root: Path, day: date, route: str, rows: list[tuple[str, float]]) -> None:
    path = root / "holdings" / route / f"{day:%Y%m%d}.csv"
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
        for rank, (symbol, score) in enumerate(rows, 1):
            writer.writerow(
                {
                    "date": day.isoformat(),
                    "symbol": symbol,
                    "factor": route,
                    "factor_status": "exploratory",
                    "factor_version": VERSION,
                    "score": f"{score:.12g}",
                    "rank": rank,
                    "side": "long",
                }
            )


def run_research(
    market_dir: Path,
    dataset_root: Path,
    baseline_root: Path,
    output_root: Path,
    start: date,
    end: date,
    timeout_seconds: float,
) -> Path:
    if end < start or timeout_seconds <= 0:
        raise ValueError("date range and timeout must be positive and ordered")
    market_dir, dataset_root, baseline_root = map(
        Path.resolve, (market_dir, dataset_root, baseline_root)
    )
    manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("dataset_version") != "v2":
        raise ValueError("R-23 requires the shared v2 evaluation dataset")
    files = sorted(market_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no market CSV files in {market_dir}")
    calendar_frame = pd.read_csv(market_dir / "000001.csv", usecols=["date"])
    calendar = pd.DatetimeIndex(
        pd.to_datetime(calendar_frame["date"], errors="raise")
    ).sort_values()
    if calendar.has_duplicates:
        raise ValueError("reference market calendar contains duplicate dates")
    signal_mask = (calendar >= pd.Timestamp(start)) & (calendar <= pd.Timestamp(end))
    signal_positions = np.flatnonzero(signal_mask)
    signal_dates = [calendar[position].date() for position in signal_positions]
    if not signal_dates:
        raise ValueError("no signal dates in requested period")
    date_to_position = pd.Series(np.arange(len(calendar)), index=calendar)
    symbols = np.asarray([path.stem.zfill(6) for path in files], dtype=object)
    score_matrices = {
        route: np.full((len(files), len(signal_dates)), np.nan, dtype=np.float32)
        for route in ROUTES[:6]
    }
    input_records = []
    started = time.monotonic()
    for stock_index, file_path in enumerate(files):
        frame = pd.read_csv(file_path, usecols=["date", "close", "volume", "amount", "adj_factor"])
        dates = pd.DatetimeIndex(pd.to_datetime(frame["date"], errors="raise"))
        if dates.has_duplicates:
            raise ValueError(f"duplicate daily rows in {file_path.name}")
        positions = date_to_position.reindex(dates)
        if positions.isna().any():
            raise ValueError(f"daily row outside reference calendar in {file_path.name}")
        row_indices = positions.to_numpy(dtype=np.int64)
        arrays = {}
        factor_aligned = np.full(len(calendar), np.nan, dtype=np.float64)
        for field in FIELDS:
            values = pd.to_numeric(frame[field], errors="coerce").to_numpy(dtype=np.float64)
            aligned = np.full(len(calendar), np.nan, dtype=np.float64)
            if field == "close":
                factor = pd.to_numeric(frame["adj_factor"], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                factor_aligned[row_indices] = factor
                values = values * factor
            aligned[row_indices] = values
            arrays[field] = aligned
        current = _route_scores(arrays, signal_positions, factor_aligned[signal_positions])
        for route in ROUTES[:6]:
            score_matrices[route][stock_index] = current[route].astype(np.float32)
        input_records.append({"path": str(file_path), "sha256": _sha256(file_path)})
        if (stock_index + 1) % 500 == 0 or stock_index + 1 == len(files):
            elapsed = time.monotonic() - started
            print(
                f"R-23 scoring {stock_index + 1}/{len(files)} securities, elapsed={elapsed:.1f}s",
                flush=True,
            )
        if time.monotonic() - started > timeout_seconds:
            raise TimeoutError(f"R-23 candidate generation exceeded {timeout_seconds} seconds")

    _add_combined_routes(score_matrices, symbols)
    config = {
        "strategy": "R-23 moving-average convergence",
        "version": VERSION,
        "routes": ROUTES,
        "fields": FIELDS,
        "windows": WINDOWS,
        "top_k": 100,
        "baseline_routes": BASELINE_ROUTES,
        "signal_period": [start.isoformat(), end.isoformat()],
        "formula": "sample std of MA1,5,10,20,60,120; raw=-log1p(std), cv=-std/mean",
        "price_basis": "close*adj_factor",
        "future_labels_used_for_candidates": False,
        "unavailable_routes": {
            "r23_trcf_raw": "turnover is absent from daily CSV",
            "r23_trcf_cv": "turnover is absent from daily CSV",
        },
        "limitations": [
            "production first-availability timestamps are unverified",
            "explicit suspension status is absent",
            "supplier revision history is unverified",
        ],
    }
    run_id = f"r23_ma_convergence_{start:%Y%m%d}_{end:%Y%m%d}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{fingerprint(config)[:8]}"
    final_root = output_root.resolve() / run_id
    if final_root.exists():
        raise FileExistsError(final_root)
    building = final_root.with_name(f"{final_root.name}.building-{uuid.uuid4().hex[:8]}")
    recall_root = building / "recall"
    recall_root.mkdir(parents=True)
    coverage = []
    for day_index, day in enumerate(signal_dates):
        for route in ROUTES:
            values = score_matrices[route][:, day_index]
            valid = np.flatnonzero(np.isfinite(values))
            ordered = valid[np.lexsort((symbols[valid], -values[valid]))[:100]]
            rows = [(files[index].stem.zfill(6), float(values[index])) for index in ordered]
            _write_holdings(recall_root, day, route, rows)
        coverage.append(
            {
                "signal_date": day.isoformat(),
                **{
                    f"{route}_valid": int(np.isfinite(score_matrices[route][:, day_index]).sum())
                    for route in ROUTES
                },
            }
        )
    source_holdings = baseline_root / "recall" / "holdings"
    for route in BASELINE_ROUTES:
        for day in signal_dates:
            src = source_holdings / route / f"{day:%Y%m%d}.csv"
            if not src.is_file():
                raise FileNotFoundError(f"baseline holding missing: {src}")
            target = recall_root / "holdings" / route / src.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
    write_csv(
        recall_root / "coverage.csv",
        ["signal_date", *[f"{route}_valid" for route in ROUTES]],
        coverage,
    )
    write_json(
        recall_root / "factor_catalog.json",
        [
            {"name": route, "version": VERSION, "status": "exploratory", "backtests": {}}
            for route in (*ROUTES, *BASELINE_ROUTES)
        ],
    )
    write_json(
        recall_root / "research_definition.json",
        config
        | {
            "dataset_version": "v2",
            "dataset_manifest_sha256": _sha256(dataset_root / "manifest.json"),
        },
    )
    provenance = read_git_provenance(Path(__file__).resolve().parents[3])
    artifact = ArtifactManifest(
        stage="stage1",
        run_id=run_id,
        stage_root=recall_root,
        config_fingerprint=fingerprint(config),
        data_fingerprint=fingerprint(input_records),
        code_fingerprint=fingerprint({"module": _sha256(Path(__file__).resolve())}),
        configuration=config,
        input_files=input_records,
        git_commit=provenance.get("git_commit"),
        git_worktree_dirty=provenance.get("git_worktree_dirty"),
    )
    for output in sorted(recall_root.rglob("*")):
        if output.is_file() and output.name != "manifest.json":
            artifact.track(output)
    artifact.write()
    building.rename(final_root)
    try:
        single = evaluate_outputs(
            final_root / "recall",
            dataset_root,
            recall_top_n=100,
            output_root=final_root / "evaluations" / "single_route_all",
        )
        unified = compute_multi_route_report(
            final_root,
            final_root / "evaluations" / "recall_report.csv",
            cap=500,
            dataset_root=dataset_root,
            baseline_routes=BASELINE_ROUTES,
            added_routes=ROUTES,
            seed=20261220,
        )
        write_json(
            final_root / "run_summary.json",
            {
                "run_id": run_id,
                "status": "complete",
                "single_route_evaluation": str(single),
                "unified_report": str(unified),
                "baseline_routes": BASELINE_ROUTES,
                "added_routes": ROUTES,
                "labels_used_after_candidates_frozen": True,
                "elapsed_seconds": round(time.monotonic() - started, 2),
            },
        )
        return final_root
    except BaseException as exc:
        write_json(final_root / "FAILED.json", {"status": "evaluation_failed", "error": str(exc)})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument(
        "--output-root", type=Path, default=Path("output/recall_pipeline/ma_convergence/runs")
    )
    parser.add_argument("--start", type=date.fromisoformat, default=date(2021, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025, 12, 31))
    parser.add_argument("--timeout-seconds", type=float, default=7200)
    args = parser.parse_args()
    print(
        run_research(
            args.market_dir,
            args.dataset_root,
            args.baseline_root,
            args.output_root,
            args.start,
            args.end,
            args.timeout_seconds,
        )
    )


if __name__ == "__main__":
    main()
