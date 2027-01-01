"""Independent, fingerprinted recall, ranking, and portfolio phases."""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
import logging
import math
import platform
import shutil
from bisect import bisect_left, bisect_right
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from recall.combine import FUSION_OUTPUT_CAP, round_robin_candidates
from recall.recall_r24_market_diffusion import R24MarketDiffusion, quarter_start

from ..application.factory import build_data_source
from .backtest import run_target_backtest
from .baseline_catalog import validate_baseline_catalog
from .config import RecallPipelineConfig
from .data import load_memory_data_source
from .factor_compute import VECTORIZED_FACTORS, compute_factor_matrix
from .factors import build_factors
from .html_report import generate_model_report, generate_stage1_reports
from .metrics import analyze_factor_matrices
from .models import build_allocation_model, build_selection_model
from .neutralization import neutralize_scores
from .point_in_time import PointInTimeDataSource
from .storage import (
    ArtifactManifest,
    describe_csv_inputs,
    fingerprint,
    read_git_provenance,
    sha256_file,
    write_csv,
    write_json,
)

logger = logging.getLogger(__name__)

STAGE_DIRECTORIES = {
    "stage1": "recall",
    "stage2": "rank",
    "stage3": "portfolio",
}


class RecallPipelineRunner:
    """Run stage 1, 2, and 3 independently from a shared, reproducible config."""

    def __init__(
        self,
        config: RecallPipelineConfig,
        data_source=None,
        factor_factories: Optional[dict[str, Callable[..., Any]]] = None,
        selection_model_factories: Optional[dict[str, Callable[..., Any]]] = None,
        allocation_model_factories: Optional[dict[str, Callable[..., Any]]] = None,
    ):
        config.validate()
        self.config = config
        self.base_data_source = data_source or build_data_source(config.backtest)
        coverage_reader = getattr(self.base_data_source, "get_metadata_coverage", None)
        coverage = coverage_reader() if callable(coverage_reader) else {}
        self.available_input_fields = set(coverage.get("capabilities", []))
        self.factor_factories = factor_factories
        self.selection_model_factories = selection_model_factories
        self.allocation_model_factories = allocation_model_factories
        configured_inputs = [
            value
            for value in (
                config.backtest.sector_data_path,
                config.backtest.corporate_actions_path,
                config.backtest.data_quality_exclusions_path,
                (
                    str(Path(config.backtest.point_in_time_fundamentals_path) / "manifest.json")
                    if config.backtest.point_in_time_fundamentals_path
                    else None
                ),
                (
                    str(Path(config.backtest.historical_reference_path) / "manifest.json")
                    if config.backtest.historical_reference_path
                    else None
                ),
            )
            if value
        ]
        for specification in config.factors:
            params = specification.get("params", {})
            if specification.get("script") == "recall_r24_market_diffusion":
                if specification.get("status", "exploratory") == "published":
                    raise ValueError("R-24 market diffusion is an exploratory research route")
                factor = R24MarketDiffusion(
                    specification.get("name", "r24_market_diffusion"), **params
                )
                start = quarter_start(config.backtest.start_date)
                quarters = []
                while start <= config.backtest.end_date:
                    quarters.append(start)
                    start = date(start.year + (start.month == 10), (start.month + 2) % 12 + 1, 1)
                configured_inputs.extend(str(path) for path in factor.snapshot_files(quarters))
            minute_root = params.get("minute_data_root") if isinstance(params, dict) else None
            if not minute_root:
                continue
            root = Path(minute_root).expanduser().resolve()
            partition_paths = sorted(
                path
                for year in root.iterdir()
                if year.is_dir() and year.name.isdigit()
                for path in year.glob("hs_quant_base_*.json")
            )
            partition_dates = [
                date.fromisoformat(f"{path.stem[-8:-4]}-{path.stem[-4:-2]}-{path.stem[-2:]}")
                for path in partition_paths
            ]
            if partition_dates != sorted(set(partition_dates)):
                raise ValueError(f"Minute PIT partitions must be uniquely sorted under {root}")
            first = max(0, bisect_left(partition_dates, config.backtest.start_date) - 20)
            last = bisect_right(partition_dates, config.backtest.end_date)
            configured_inputs.extend(str(path) for path in partition_paths[first:last])
        self.input_files = describe_csv_inputs(
            config.backtest.data_root,
            [*configured_inputs, *config.external_inputs],
        )
        self.data_fingerprint = fingerprint(self.input_files)
        package_root = Path(__file__).resolve().parents[2]
        project_root = Path(__file__).resolve().parents[3]
        self.git_provenance = read_git_provenance(project_root)
        code_files = {
            path.relative_to(package_root).as_posix(): sha256_file(path)
            for path in sorted(package_root.rglob("*.py"))
        }
        self.code_fingerprint = fingerprint(code_files)
        self.stage_configurations = {}
        self.config_fingerprints = {}
        for stage in ("stage1", "stage2", "stage3"):
            configuration = self._stage_configuration(stage)
            self.stage_configurations[stage] = configuration
            self.config_fingerprints[stage] = fingerprint(
                {
                    "configuration": configuration,
                    "code_fingerprint": self.code_fingerprint,
                    "data_fingerprint": self.data_fingerprint,
                    "git_provenance": self.git_provenance,
                }
            )
        self.run_id = fingerprint(
            {
                "pipeline_id": config.pipeline_id,
                "stage1_fingerprint": self.config_fingerprints["stage1"],
                "data_fingerprint": self.data_fingerprint,
                "code_fingerprint": self.code_fingerprint,
                "git_provenance": self.git_provenance,
            }
        )[:20]
        self.run_root = Path(config.output_root).resolve() / config.pipeline_id / self.run_id
        self._memory_source = None
        self._dates = None
        self._factor_instances = None

    def run_stage1(self, force: bool = False) -> dict:
        stage_root = self._stage_root("stage1")
        existing = self._existing_manifest(stage_root, "stage1", force)
        if existing:
            self._write_run_manifest()
            return existing
        self._prepare_empty_stage(stage_root, force)
        self._write_run_manifest()
        factors = self._build_factors()
        factor_metadata = self._factor_metadata(factors)
        factor_candidate_rules = {
            factor.name: {
                "quantile": specification.get("candidate_quantile", self.config.factor_quantile),
                "limit": specification.get("candidate_limit", self.config.candidate_per_factor),
            }
            for factor, specification in zip(factors, self.config.factors)
        }
        dates = self._signal_dates()
        source = self._get_memory_source(factors)
        symbols = source.available_symbols()
        symbol_index = {symbol: index for index, symbol in enumerate(symbols)}
        factor_names = [factor.name for factor in factors]
        matrices = {
            name: np.full((len(dates), len(symbols)), np.nan, dtype=np.float64)
            for name in factor_names
        }
        score_root = stage_root / "holdings"
        data_rows = []
        panel_date_index = {day: index for index, day in enumerate(source.dates)}

        def process_factor(factor):
            factor_rows = []
            raw_matrix = (
                compute_factor_matrix(source, factor, benchmark=self.config.backtest.benchmark)
                if type(factor) in VECTORIZED_FACTORS
                else None
            )
            for date_index, day in enumerate(dates):
                universe = [
                    symbol
                    for symbol in source.get_universe(day)
                    if symbol in symbol_index and symbol != self.config.backtest.benchmark
                ]
                if not universe:
                    factor_scores = {}
                else:
                    if raw_matrix is None:
                        point_in_time_source = PointInTimeDataSource(source, day)
                        raw_values = factor.compute(universe, day, point_in_time_source)
                    else:
                        panel_row = raw_matrix[panel_date_index[day]]
                        raw_values = {
                            symbol: float(panel_row[symbol_index[symbol]]) for symbol in universe
                        }
                    processed = factor.preprocess(raw_values)
                    if type(factor) is not R24MarketDiffusion:
                        processed = neutralize_scores(
                            processed, day, source, self.config.neutralization
                        )
                    factor_scores = {}
                    for symbol, value in processed.items():
                        score = float(value)
                        if math.isfinite(score) and symbol in symbol_index:
                            factor_scores[symbol] = score
                            matrices[factor.name][date_index, symbol_index[symbol]] = score

                ordered = sorted(factor_scores.items(), key=lambda item: (-item[1], item[0]))
                candidate_rule = factor_candidate_rules[factor.name]
                long_count = (
                    min(
                        len(ordered),
                        max(1, int(math.floor(len(ordered) * candidate_rule["quantile"]))),
                        candidate_rule["limit"],
                    )
                    if len(ordered) >= self.config.minimum_cross_section
                    else 0
                )
                if type(factor) is R24MarketDiffusion:
                    long_count = len(ordered)
                    if universe:
                        write_json(
                            stage_root / "r24_diagnostics" / factor.name / f"{day:%Y%m%d}.json",
                            factor.last_diagnostics,
                        )
                bottom = ordered[-long_count:] if long_count else []
                selected = [
                    {
                        "date": day.isoformat(),
                        "symbol": symbol,
                        "factor": factor.name,
                        "factor_status": factor_metadata[factor.name]["status"],
                        "factor_version": factor_metadata[factor.name]["version"] or "",
                        "score": score,
                        "rank": rank,
                        "side": "long",
                    }
                    for rank, (symbol, score) in enumerate(ordered[:long_count], start=1)
                ]
                bottom_start_rank = max(1, len(ordered) - len(bottom) + 1)
                selected.extend(
                    {
                        "date": day.isoformat(),
                        "symbol": symbol,
                        "factor": factor.name,
                        "factor_status": factor_metadata[factor.name]["status"],
                        "factor_version": factor_metadata[factor.name]["version"] or "",
                        "score": score,
                        "rank": rank,
                        "side": "bottom",
                    }
                    for rank, (symbol, score) in enumerate(bottom, start=bottom_start_rank)
                )
                write_csv(
                    score_root / factor.name / f"{day:%Y%m%d}.csv",
                    [
                        "date",
                        "symbol",
                        "factor",
                        "factor_status",
                        "factor_version",
                        "score",
                        "rank",
                        "side",
                    ],
                    selected,
                )
                factor_rows.append(
                    {
                        "date": day.isoformat(),
                        "factor": factor.name,
                        "universe_size": len(factor_scores),
                        "long_candidates": long_count,
                        "bottom_candidates": long_count,
                    }
                )
            return factor_rows

        worker_count = min(self.config.factor_workers, len(factors))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            for factor_rows in executor.map(process_factor, factors):
                data_rows.extend(factor_rows)

        factor_order = {factor.name: index for index, factor in enumerate(factors)}
        data_rows.sort(key=lambda row: (row["date"], factor_order[row["factor"]]))
        forward_matrices = self._forward_return_matrices(source, dates, symbols)
        diagnostics = analyze_factor_matrices(
            dates,
            symbols,
            matrices,
            forward_matrices,
            factor_names,
            self.config.factor_quantile,
            self.config.minimum_cross_section,
            self.config.exact_duplicate_tolerance,
            self.config.high_correlation_threshold,
        )
        write_json(stage_root / "factor_metrics.json", diagnostics["factor_summary"])
        write_csv(
            stage_root / "factor_daily_metrics.csv",
            [
                "date",
                "factor",
                "ic",
                "rank_ic",
                "long_top_return",
                "long_bottom_return",
                "short_bottom_directional_return",
                "long_short_spread",
            ],
            diagnostics["daily_metrics"],
        )
        write_csv(
            stage_root / "factor_correlation.csv",
            [
                "factor_a",
                "factor_b",
                "comparison_days",
                "mean_cross_sectional_correlation",
                "mean_rank_correlation",
                "exact_score_match_ratio",
                "exact_rank_match_ratio",
                "mean_top_quantile_jaccard",
                "exact_duplicate",
                "highly_redundant",
                "correlation_direction",
            ],
            diagnostics["factor_correlation"],
        )
        score_correlation_matrix = self._correlation_matrix(
            factor_names,
            diagnostics["factor_correlation"],
            "mean_cross_sectional_correlation",
        )
        rank_correlation_matrix = self._correlation_matrix(
            factor_names,
            diagnostics["factor_correlation"],
            "mean_rank_correlation",
        )
        write_csv(
            stage_root / "factor_correlation_matrix.csv",
            ["factor", *factor_names],
            score_correlation_matrix,
        )
        write_csv(
            stage_root / "factor_rank_correlation_matrix.csv",
            ["factor", *factor_names],
            rank_correlation_matrix,
        )
        write_json(
            stage_root / "redundant_factors.json",
            {
                "exact_duplicates": [
                    row for row in diagnostics["factor_correlation"] if row["exact_duplicate"]
                ],
                "highly_redundant": [
                    row for row in diagnostics["factor_correlation"] if row["highly_redundant"]
                ],
                "thresholds": {
                    "exact_duplicate_tolerance": self.config.exact_duplicate_tolerance,
                    "high_correlation_threshold": self.config.high_correlation_threshold,
                },
            },
        )
        write_csv(
            stage_root / "factor_universe_coverage.csv",
            ["date", "factor", "universe_size", "long_candidates", "bottom_candidates"],
            data_rows,
        )

        backtest_results = []
        factor_backtests = {factor.name: {} for factor in factors}
        factor_acceptance = {
            factor.name: self._factor_acceptance(
                diagnostics["factor_summary"][factor.name], factor_metadata[factor.name]
            )
            for factor in factors
        }

        def backtest_factor(factor):
            side_results = {}
            for side in ("long", "bottom"):
                rule = factor_candidate_rules[factor.name]
                targets = self._factor_targets(
                    matrices[factor.name],
                    symbols,
                    dates,
                    side,
                    quantile=rule["quantile"],
                    candidate_limit=rule["limit"],
                )
                result = run_target_backtest(
                    replace(self.config.backtest),
                    source,
                    targets,
                    f"{factor.name}_{side}",
                    stage_root / "backtests" / factor.name / side,
                )
                result.update(
                    {
                        "factor_name": factor.name,
                        "factor_status": factor_metadata[factor.name]["status"],
                        "factor_version": factor_metadata[factor.name]["version"],
                        "ic_acceptance": factor_acceptance[factor.name],
                        "input_available": factor_metadata[factor.name]["input_available"],
                        "missing_fields": factor_metadata[factor.name]["missing_fields"],
                    }
                )
                write_json(
                    stage_root / "backtests" / factor.name / side / "backtest.json",
                    result,
                )
                side_results[side] = result
            return factor, side_results

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            for factor, side_results in executor.map(backtest_factor, factors):
                factor_backtests[factor.name] = side_results
                backtest_results.extend(side_results[side] for side in ("long", "bottom"))
        write_json(stage_root / "backtest_summary.json", backtest_results)

        factor_catalog = []
        for factor in factors:
            metadata = factor_metadata[factor.name]
            record = {
                **metadata,
                "metrics": diagnostics["factor_summary"][factor.name],
                "ic_acceptance": factor_acceptance[factor.name],
                "backtests": {
                    side: {
                        "summary": factor_backtests[factor.name][side],
                        "directory": f"backtests/{factor.name}/{side}",
                    }
                    for side in ("long", "bottom")
                },
            }
            if metadata["status"] == "published":
                release_path = (
                    stage_root
                    / "published"
                    / factor.name
                    / metadata["version"]
                    / "factor_release.json"
                )
                release_record = {
                    "schema_version": 1,
                    "factor": metadata,
                    "metrics": diagnostics["factor_summary"][factor.name],
                    "backtests": factor_backtests[factor.name],
                    "run_id": self.run_id,
                    "config_fingerprint": self.config_fingerprints["stage1"],
                    "data_fingerprint": self.data_fingerprint,
                    "code_fingerprint": self.code_fingerprint,
                    **self.git_provenance,
                }
                write_json(release_path, release_record)
                record["release_artifact"] = release_path.relative_to(stage_root).as_posix()
            factor_catalog.append(record)
        write_json(stage_root / "factor_catalog.json", factor_catalog)
        generate_stage1_reports(
            stage_root,
            self.run_id,
            self.data_fingerprint,
            self.code_fingerprint,
        )

        manifest = self._manifest(stage_root, "stage1")
        for artifact in stage_root.rglob("*"):
            if artifact.is_file() and artifact.name != "manifest.json":
                manifest.track(artifact)
        manifest.write()
        result = ArtifactManifest.verify(stage_root, "stage1")
        self._write_run_manifest()
        return result

    def run_stage2(self, force: bool = False) -> dict:
        upstream = ArtifactManifest.verify(self._stage_root("stage1"), "stage1")
        selected_factors = self._factors_for_scope(self._build_factors())
        if not selected_factors:
            raise ValueError(
                f"Stage 2 has no factors in selection_factor_scope={self.config.selection_factor_scope!r}"
            )
        stage_root = self._stage_root("stage2")
        existing = self._existing_manifest(
            stage_root, "stage2", force, {"stage1": self._manifest_hash(upstream)}
        )
        if existing:
            self._write_run_manifest()
            return existing
        self._prepare_empty_stage(stage_root, force)
        self._write_run_manifest()
        dates = self._signal_dates()
        factor_names = [factor.name for factor in selected_factors]
        ranker = build_selection_model(self.config.selection_model, self.selection_model_factories)
        targets = {}
        predictions_root = stage_root / "predictions"
        session_summaries = []

        for index, day in enumerate(dates):
            factor_candidates = {}
            routes = {}
            for factor_name in factor_names:
                ranked_symbols = []
                path = self._factor_day_path(factor_name, day)
                with path.open("r", encoding="utf-8", newline="") as stream:
                    for row in csv.DictReader(stream):
                        if row["side"] != "long":
                            continue
                        symbol = row["symbol"]
                        factor_candidates.setdefault(symbol, {})[factor_name] = float(row["score"])
                        ranked_symbols.append((int(row["rank"]), symbol))
                routes[factor_name] = [symbol for _, symbol in sorted(ranked_symbols)]
            merged_count = len(factor_candidates)
            # F00 的轮询前缀一致，合并和融合两次截断可以一次完成。
            budget = min(self.config.max_merged_candidates, FUSION_OUTPUT_CAP)
            if merged_count > budget:
                retained = round_robin_candidates(routes, sorted(routes), budget)
                factor_candidates = {symbol: factor_candidates[symbol] for symbol in retained}
            scores = ranker.score(factor_candidates)
            normalized_scores = {}
            for symbol, score in scores.items():
                value = float(score)
                if not math.isfinite(value):
                    raise ValueError(
                        f"Selection model returned a non-finite score for {symbol} on {day}"
                    )
                if symbol not in factor_candidates:
                    raise ValueError(
                        f"Selection model returned a symbol outside the candidate set: {symbol}"
                    )
                normalized_scores[symbol] = value
            ranked = sorted(normalized_scores.items(), key=lambda item: (-item[1], item[0]))
            selected = ranked[: self.config.top_n]
            selected_symbols = {symbol for symbol, _ in selected}
            write_csv(
                predictions_root / f"{day:%Y%m%d}.csv",
                [
                    "date",
                    "symbol",
                    "score",
                    "rank",
                    "selected",
                    "factor_count",
                    "candidate_factors",
                ],
                [
                    {
                        "date": day.isoformat(),
                        "symbol": symbol,
                        "score": score,
                        "rank": rank,
                        "selected": symbol in selected_symbols,
                        "factor_count": len(factor_candidates[symbol]),
                        "candidate_factors": "|".join(sorted(factor_candidates[symbol])),
                    }
                    for rank, (symbol, score) in enumerate(ranked, start=1)
                ],
            )
            per_name_weight = (
                min(
                    self.config.target_invested_weight / len(selected),
                    self._position_cap(),
                )
                if selected
                else 0.0
            )
            targets[day] = {symbol: per_name_weight for symbol, _ in selected}
            session_summaries.append(
                {
                    "date": day.isoformat(),
                    "merged_count": merged_count,
                    "rank_input_count": len(factor_candidates),
                    "candidate_count": len(scores),
                    "selected_count": len(selected),
                    "unallocated_cash_weight": max(0.0, 1.0 - per_name_weight * len(selected)),
                }
            )
            if index == 0 or (index + 1) % 20 == 0 or index + 1 == len(dates):
                logger.info("Stage 2 selection: %d/%d sessions", index + 1, len(dates))

        source = self._get_memory_source(self._build_factors())
        backtest = run_target_backtest(
            replace(self.config.backtest),
            source,
            targets,
            "stage2_stock_selection",
            stage_root / "backtest",
        )
        write_csv(
            stage_root / "daily_summary.csv",
            [
                "date",
                "merged_count",
                "rank_input_count",
                "candidate_count",
                "selected_count",
                "unallocated_cash_weight",
            ],
            session_summaries,
        )
        write_json(
            stage_root / "model.json",
            {
                "model": self.config.selection_model,
                "top_n": self.config.top_n,
                "max_merged_candidates": self.config.max_merged_candidates,
                "candidate_merge": "rank_then_factor_name_unique_v1",
                "input_factors": [
                    metadata for metadata in self._factor_metadata(selected_factors).values()
                ],
                "input_stage": str(self._stage_root("stage1")),
                "backtest": backtest,
            },
        )
        generate_model_report(
            stage_root,
            stage="rank",
            run_id=self.run_id,
            data_fingerprint=self.data_fingerprint,
            code_fingerprint=self.code_fingerprint,
            model=self.config.selection_model,
            backtest=backtest,
        )
        manifest = self._manifest(stage_root, "stage2", {"stage1": self._manifest_hash(upstream)})
        for artifact in stage_root.rglob("*"):
            if artifact.is_file() and artifact.name != "manifest.json":
                manifest.track(artifact)
        manifest.write()
        result = ArtifactManifest.verify(stage_root, "stage2")
        self._write_run_manifest()
        return result

    def run_stage3(self, force: bool = False) -> dict:
        upstream = ArtifactManifest.verify(self._stage_root("stage2"), "stage2")
        stage_root = self._stage_root("stage3")
        existing = self._existing_manifest(
            stage_root, "stage3", force, {"stage2": self._manifest_hash(upstream)}
        )
        if existing:
            self._write_run_manifest()
            return existing
        self._prepare_empty_stage(stage_root, force)
        self._write_run_manifest()
        allocator = build_allocation_model(
            self.config.allocation_model,
            self.config.target_invested_weight,
            self._position_cap(),
            self.allocation_model_factories,
        )
        dates = self._signal_dates()
        targets = {}
        allocations_root = stage_root / "allocations"
        summaries = []
        for index, day in enumerate(dates):
            source_path = self._stage_root("stage2") / "predictions" / f"{day:%Y%m%d}.csv"
            selected_scores = {}
            with source_path.open("r", encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    if row["selected"].lower() == "true":
                        selected_scores[row["symbol"]] = float(row["score"])
            weights, cash_weight = allocator.allocate(selected_scores)
            if not math.isfinite(float(cash_weight)) or cash_weight < -1e-10:
                raise ValueError(f"Allocation model returned invalid cash weight on {day}")
            if any(
                not math.isfinite(float(weight))
                or weight < -1e-10
                or weight > self._position_cap() + 1e-8
                for weight in weights.values()
            ):
                raise ValueError(f"Allocation model returned invalid stock weights on {day}")
            if any(symbol not in selected_scores for symbol in weights):
                raise ValueError(f"Allocation model returned a non-candidate symbol on {day}")
            if abs(sum(weights.values()) + cash_weight - 1.0) > 1e-8:
                raise ValueError(f"Allocation weights do not sum to one on {day}")
            targets[day] = weights
            allocation_rows = [
                {
                    "date": day.isoformat(),
                    "symbol": symbol,
                    "score": selected_scores[symbol],
                    "weight": weight,
                    "asset_type": "stock",
                }
                for symbol, weight in sorted(weights.items())
            ]
            allocation_rows.append(
                {
                    "date": day.isoformat(),
                    "symbol": "CASH",
                    "score": "",
                    "weight": cash_weight,
                    "asset_type": "cash",
                }
            )
            write_csv(
                allocations_root / f"{day:%Y%m%d}.csv",
                ["date", "symbol", "score", "weight", "asset_type"],
                allocation_rows,
            )
            summaries.append(
                {
                    "date": day.isoformat(),
                    "positions": len(weights),
                    "invested_weight": sum(weights.values()),
                    "cash_weight": cash_weight,
                }
            )
            if index == 0 or (index + 1) % 20 == 0 or index + 1 == len(dates):
                logger.info("Stage 3 allocation: %d/%d sessions", index + 1, len(dates))

        source = self._get_memory_source(self._build_factors())
        backtest = run_target_backtest(
            replace(self.config.backtest),
            source,
            targets,
            "stage3_position_allocation",
            stage_root / "backtest",
        )
        write_csv(
            stage_root / "daily_summary.csv",
            ["date", "positions", "invested_weight", "cash_weight"],
            summaries,
        )
        write_json(
            stage_root / "model.json",
            {
                "model": self.config.allocation_model,
                "input_stage": str(self._stage_root("stage2")),
                "backtest": backtest,
            },
        )
        generate_model_report(
            stage_root,
            stage="portfolio",
            run_id=self.run_id,
            data_fingerprint=self.data_fingerprint,
            code_fingerprint=self.code_fingerprint,
            model=self.config.allocation_model,
            backtest=backtest,
        )
        manifest = self._manifest(stage_root, "stage3", {"stage2": self._manifest_hash(upstream)})
        for artifact in stage_root.rglob("*"):
            if artifact.is_file() and artifact.name != "manifest.json":
                manifest.track(artifact)
        manifest.write()
        result = ArtifactManifest.verify(stage_root, "stage3")
        self._write_run_manifest()
        return result

    def run_all(self, force: bool = False) -> dict:
        stage1 = self.run_stage1(force=force)
        stage2 = self.run_stage2(force=force)
        stage3 = self.run_stage3(force=force)
        return {
            "run_id": self.run_id,
            "recall": stage1,
            "rank": stage2,
            "portfolio": stage3,
        }

    def run_recall(self, force: bool = False) -> dict:
        return self.run_stage1(force=force)

    def validate_baselines(self) -> dict:
        """Validate frozen per-route baseline files without recomputing them."""
        if not self.config.baseline_catalog_root:
            raise ValueError("baseline_catalog_root is required for baseline validation")
        return validate_baseline_catalog(
            self.config.baseline_catalog_root,
            self.config.start_date,
            self.config.end_date,
            self.config.factors,
        )

    def run_rank(self, force: bool = False) -> dict:
        return self.run_stage2(force=force)

    def run_portfolio(self, force: bool = False) -> dict:
        return self.run_stage3(force=force)

    def _factor_targets(
        self,
        factor_matrix,
        symbols,
        dates,
        side,
        *,
        quantile: float | None = None,
        candidate_limit: int | None = None,
    ):
        quantile = self.config.factor_quantile if quantile is None else quantile
        candidate_limit = (
            self.config.candidate_per_factor if candidate_limit is None else candidate_limit
        )
        targets = {}
        for date_index, day in enumerate(dates):
            row = factor_matrix[date_index]
            eligible = np.flatnonzero(np.isfinite(row))
            selected = []
            if len(eligible) >= self.config.minimum_cross_section:
                ordered = sorted(
                    eligible.tolist(),
                    key=lambda index: (float(row[index]), symbols[index]),
                )
                count = max(
                    1,
                    int(math.floor(len(ordered) * quantile)),
                )
                count = min(count, candidate_limit)
                chosen = ordered[-count:] if side == "long" else ordered[:count]
                selected = [symbols[index] for index in chosen]
            weight = self.config.target_invested_weight / len(selected) if selected else 0.0
            weight = min(weight, self._position_cap())
            targets[day] = {symbol: weight for symbol in selected}
        return targets

    def _forward_return_matrices(self, source, dates, symbols):
        symbol_index = {symbol: index for index, symbol in enumerate(symbols)}
        close_matrix = np.full((len(dates), len(symbols)), np.nan, dtype=np.float64)
        for day_index, day in enumerate(dates):
            prices = source.get_adjusted_close_prices_batch(symbols, day)
            for symbol, price in prices.items():
                if price > 0:
                    close_matrix[day_index, symbol_index[symbol]] = price
        results = {}
        for horizon in self.config.forward_horizons:
            matrix = np.full_like(close_matrix, np.nan)
            if horizon < len(dates):
                start = close_matrix[:-horizon]
                end = close_matrix[horizon:]
                valid = np.isfinite(start) & np.isfinite(end) & (start > 0)
                matrix[:-horizon][valid] = end[valid] / start[valid] - 1.0
            results[horizon] = matrix
        return results

    def _signal_dates(self):
        if self._dates is None:
            base = self.base_data_source.get_trading_days(
                self.config.start_date, self.config.end_date
            )
            if not base:
                raise ValueError("No market sessions in the configured factor period")
            reference_root = getattr(self.config.backtest, "historical_reference_path", None)
            if reference_root:
                calendar = self.base_data_source.get_trading_days(
                    self.config.start_date - timedelta(days=10), self.config.end_date
                )
                previous_session = {
                    calendar[index]: calendar[index - 1] for index in range(1, len(calendar))
                }
                missing = [
                    day.isoformat()
                    for day in base
                    if day not in previous_session
                    or not (
                        Path(reference_root) / f"{previous_session[day]:%Y%m%d}.jsonl.gz"
                    ).is_file()
                ]
                if missing:
                    raise ValueError(
                        "Historical valuation snapshots are missing for signal dates: "
                        f"{missing[:10]}"
                    )
            fundamentals_root = getattr(
                self.config.backtest, "point_in_time_fundamentals_path", None
            )
            if fundamentals_root:
                missing = [
                    day.isoformat()
                    for day in base
                    if not (Path(fundamentals_root) / f"{day:%Y%m%d}.csv").is_file()
                ]
                if missing:
                    raise ValueError(
                        "PIT fundamentals have no previous-session snapshot for signal dates: "
                        f"{missing[:10]}"
                    )
            self._dates = base
        return list(self._dates)

    def _build_factors(self):
        if self._factor_instances is None:
            self._factor_instances = build_factors(self.config.factors, self.factor_factories)
        return self._factor_instances

    def _factor_metadata(self, factors):
        """Return lifecycle metadata keyed by each instantiated factor name."""
        metadata = {}
        for factor, specification in zip(factors, self.config.factors):
            status = self.config.factor_status(specification)
            definition = {
                "type": type(factor).__name__,
                "script": specification.get("script"),
                "name": factor.name,
                "params": specification.get("params", {}),
                "status": status,
                "version": specification.get("version"),
                "release": specification.get("release") if status == "published" else None,
                "required_fields": factor.requires(),
            }
            metadata[factor.name] = {
                **definition,
                "definition_fingerprint": fingerprint(definition),
                "input_sources": {
                    field: source
                    for field, source in (
                        (
                            "market_cap",
                            "PIT 分钟分区 post_close.circ_mv，流通市值，单位按亿元换算成人民币",
                        ),
                        ("pe_ratio", "PIT 分钟分区 post_close.pe_ttm"),
                        ("pb_ratio", "Eastmoney historical_reference 的 pb_mrq"),
                    )
                    if field in definition["required_fields"]
                },
                "fundamental_availability_lag": "one observed trading session",
                "missing_fields": sorted(
                    set(definition["required_fields"]) - self.available_input_fields
                ),
                "input_available": not (
                    set(definition["required_fields"]) - self.available_input_fields
                ),
            }
        return metadata

    def _factor_acceptance(self, metrics, metadata):
        """Evaluate the configured IC gate after causal factor evaluation."""
        horizon = str(self.config.ic_acceptance_horizon)
        horizon_metrics = metrics.get("horizons", {}).get(horizon, {})
        observed = horizon_metrics.get("ic", {}).get("mean")
        passed = (
            metadata["input_available"]
            and isinstance(observed, (int, float))
            and math.isfinite(float(observed))
            and float(observed) >= float(self.config.ic_acceptance_threshold)
        )
        return {
            "horizon": self.config.ic_acceptance_horizon,
            "threshold": float(self.config.ic_acceptance_threshold),
            "observed_mean_ic": observed,
            "passed": passed,
            "input_available": metadata["input_available"],
            "missing_fields": metadata["missing_fields"],
            "reason": (
                None
                if metadata["input_available"]
                else f"missing point-in-time fields: {', '.join(metadata['missing_fields'])}"
            ),
        }

    def _factors_for_scope(self, factors):
        metadata = self._factor_metadata(factors)
        scope = self.config.selection_factor_scope
        if scope == "all":
            return list(factors)
        return [factor for factor in factors if metadata[factor.name]["status"] == scope]

    def _get_memory_source(self, factors):
        if self._memory_source is None:
            lookbacks = [
                int(getattr(factor, "days", 0)) + int(getattr(factor, "skip_recent", 0))
                for factor in factors
            ]
            warmup = self.config.warmup_calendar_days or max(180, max(lookbacks, default=0) * 3)
            self._memory_source, _ = load_memory_data_source(
                self.base_data_source,
                self.config.start_date,
                self.config.end_date,
                warmup,
                self._memory_universe(),
                cache_root=self.run_root / "cache",
                data_fingerprint=self.data_fingerprint,
                minimum_listing_sessions=self.config.minimum_listing_sessions,
            )
        return self._memory_source

    def _memory_universe(self):
        universe = getattr(self.config.backtest, "universe", None)
        if universe is None:
            return None
        return sorted(set(universe) | {self.config.backtest.benchmark})

    def _manifest(self, stage_root, stage, upstream=None):
        return ArtifactManifest(
            stage,
            self.run_id,
            stage_root,
            self.config_fingerprints[stage],
            self.data_fingerprint,
            upstream,
            self.code_fingerprint,
            self.stage_configurations[stage],
            self.input_files,
            git_commit=self.git_provenance["git_commit"],
            git_worktree_dirty=self.git_provenance["git_worktree_dirty"],
        )

    def _write_run_manifest(self):
        """Write a run-level index of stage configurations and completed stage manifests."""
        from .. import __version__

        stage_records = {}
        for stage in ("stage1", "stage2", "stage3"):
            directory_name = STAGE_DIRECTORIES[stage]
            stage_root = self._stage_root(stage)
            manifest_path = stage_root / "manifest.json"
            if not manifest_path.is_file():
                status = "incomplete" if stage_root.exists() else "missing"
                stage_records[stage] = {"status": status, "directory": directory_name}
                continue
            manifest = ArtifactManifest.verify(stage_root, stage)
            stage_records[stage] = {
                "status": "complete",
                "directory": directory_name,
                "manifest": f"{directory_name}/manifest.json",
                "manifest_sha256": sha256_file(manifest_path),
                "output_count": len(manifest.get("outputs", {})),
                "config_fingerprint": manifest["config_fingerprint"],
            }

        write_json(
            self.run_root / "run_manifest.json",
            {
                "schema_version": 1,
                "pipeline_id": self.config.pipeline_id,
                "run_id": self.run_id,
                "input_files": self.input_files,
                "data_fingerprint": self.data_fingerprint,
                "code_fingerprint": self.code_fingerprint,
                **self.git_provenance,
                "stage_configurations": self.stage_configurations,
                "stage_config_fingerprints": self.config_fingerprints,
                "software": {
                    "atropos_version": __version__,
                    "python_version": platform.python_version(),
                },
                "stages": stage_records,
            },
        )

    def _existing_manifest(self, stage_root, stage, force, upstream=None):
        if not stage_root.exists():
            return None
        if force:
            return None
        manifest_path = stage_root / "manifest.json"
        if not manifest_path.exists():
            raise ValueError(
                f"Incomplete {stage} artifacts exist. Rerun this stage with force enabled."
            )
        payload = ArtifactManifest.verify(stage_root, stage)
        expected_upstream = dict(upstream or {})
        if (
            payload.get("config_fingerprint") != self.config_fingerprints[stage]
            or payload.get("data_fingerprint") != self.data_fingerprint
            or payload.get("upstream_fingerprints", {}) != expected_upstream
        ):
            raise ValueError(
                f"{stage} artifacts are stale for the current configuration or upstream data. "
                "Rerun the stage with force enabled."
            )
        return payload

    @staticmethod
    def _manifest_hash(payload):
        return fingerprint(payload)

    def _prepare_empty_stage(self, stage_root, force):
        stage_root = Path(stage_root).resolve()
        allowed_root = self.run_root.resolve()
        try:
            stage_root.relative_to(allowed_root)
        except ValueError as exc:
            raise ValueError(f"Refusing to clear stage outside run root: {stage_root}") from exc
        if stage_root.exists():
            if not force:
                raise ValueError(f"Stage output already exists: {stage_root}")
            shutil.rmtree(stage_root)
        if force and stage_root == self._stage_root("stage1").resolve():
            self._remove_downstream_artifacts(("stage2", "stage3"))
        elif force and stage_root == self._stage_root("stage2").resolve():
            self._remove_downstream_artifacts(("stage3",))
        stage_root.mkdir(parents=True, exist_ok=True)

    def _remove_downstream_artifacts(self, stages):
        for stage in stages:
            stage_root = self._stage_root(stage).resolve()
            try:
                stage_root.relative_to(self.run_root.resolve())
            except ValueError as exc:
                raise ValueError(f"Refusing to remove path outside run root: {stage_root}") from exc
            if stage_root.exists():
                shutil.rmtree(stage_root)

    def _factor_day_path(self, factor_name, day):
        return self._stage_root("stage1") / "holdings" / factor_name / f"{day:%Y%m%d}.csv"

    def _stage_root(self, stage):
        try:
            directory_name = STAGE_DIRECTORIES[stage]
        except KeyError as exc:
            raise ValueError(f"Unknown pipeline stage {stage!r}") from exc
        return self.run_root / directory_name

    def _position_cap(self):
        configured = getattr(self.config.backtest, "max_position_pct", 1.0)
        return min(self.config.maximum_position_weight, configured)

    def _stage_configuration(self, stage):
        backtest = self.config.backtest.to_dict()
        if stage == "stage1":
            return {
                "stage": stage,
                "backtest": backtest,
                "factors": self.config.factors,
                "factor_workers": self.config.factor_workers,
                "forward_horizons": self.config.forward_horizons,
                "factor_quantile": self.config.factor_quantile,
                "neutralization": self.config.neutralization,
                "minimum_cross_section": self.config.minimum_cross_section,
                "minimum_listing_sessions": self.config.minimum_listing_sessions,
                "candidate_per_factor": self.config.candidate_per_factor,
                "target_invested_weight": self.config.target_invested_weight,
                "position_cap": self._position_cap(),
                "exact_duplicate_tolerance": self.config.exact_duplicate_tolerance,
                "high_correlation_threshold": self.config.high_correlation_threshold,
                "warmup_calendar_days": self.config.warmup_calendar_days,
                "ic_acceptance_threshold": self.config.ic_acceptance_threshold,
                "ic_acceptance_horizon": self.config.ic_acceptance_horizon,
            }
        if stage == "stage2":
            return {
                "stage": stage,
                "backtest": backtest,
                "top_n": self.config.top_n,
                "max_merged_candidates": self.config.max_merged_candidates,
                "candidate_merge": "rank_then_factor_name_unique_v1",
                "selection_model": self.config.selection_model,
                "selection_factor_scope": self.config.selection_factor_scope,
                "target_invested_weight": self.config.target_invested_weight,
                "position_cap": self._position_cap(),
                "upstream_stage1_fingerprint": self.config_fingerprints["stage1"],
            }
        if stage == "stage3":
            return {
                "stage": stage,
                "backtest": backtest,
                "allocation_model": self.config.allocation_model,
                "target_invested_weight": self.config.target_invested_weight,
                "position_cap": self._position_cap(),
                "upstream_stage2_fingerprint": self.config_fingerprints["stage2"],
            }
        raise ValueError(f"Unknown pipeline stage {stage!r}")

    @staticmethod
    def _correlation_matrix(factor_names, comparisons, field):
        matrix = {
            name: {other: (1.0 if name == other else None) for other in factor_names}
            for name in factor_names
        }
        for row in comparisons:
            left = row["factor_a"]
            right = row["factor_b"]
            matrix[left][right] = row[field]
            matrix[right][left] = row[field]
        return [{"factor": name, **matrix[name]} for name in factor_names]
