"""Configuration for the reproducible recall, ranking, and portfolio pipeline."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Optional, Union

from recall.combine import DEFAULT_MERGED_CAP, normalize_recall_release

from ..config import BacktestConfig


DEFAULT_FACTORS = [
    {"script": "recall_momentum", "name": "Momentum_20d", "params": {"days": 20, "skip_recent": 1}},
    {"script": "recall_momentum", "name": "Momentum_60d", "params": {"days": 60, "skip_recent": 1}},
    {"script": "recall_reversal", "name": "Reversal_5d", "params": {"days": 5}},
    {"script": "recall_reversal", "name": "Reversal_20d", "params": {"days": 20}},
    {"script": "recall_volatility", "name": "Volatility_20d", "params": {"days": 20}},
    {"script": "recall_turnover", "name": "Turnover_20d", "params": {"days": 20}},
    {"script": "recall_illiquidity", "name": "Illiquidity_20d", "params": {"days": 20}},
    {"script": "recall_rsi", "name": "RSI_14d", "params": {"days": 14}},
]


@dataclass
class RecallPipelineConfig:
    """Pipeline-specific options layered on the standard backtest contract."""

    backtest: BacktestConfig
    output_root: str
    pipeline_id: str = "recall_pipeline"
    factors: list[dict[str, Any]] = field(default_factory=lambda: list(DEFAULT_FACTORS))
    factor_workers: int = 4
    forward_horizons: list[int] = field(default_factory=lambda: [1, 5, 10, 20])
    factor_quantile: float = 0.20
    neutralization: str = "none"
    minimum_cross_section: int = 30
    minimum_listing_sessions: int = 20
    candidate_per_factor: int = 150
    top_n: int = 100
    max_merged_candidates: int = DEFAULT_MERGED_CAP
    maximum_position_weight: float = 0.10
    target_invested_weight: float = 0.95
    selection_model: dict[str, Any] = field(
        default_factory=lambda: {"type": "equal_weight_factor_ranker", "version": "1"}
    )
    allocation_model: dict[str, Any] = field(
        default_factory=lambda: {"type": "score_softmax", "version": "1"}
    )
    selection_factor_scope: str = "published"
    rough_rank_published: bool = False
    fine_rank_published: bool = False
    position_published: bool = False
    external_inputs: list[str] = field(default_factory=list)
    baseline_catalog_root: Optional[str] = None
    exact_duplicate_tolerance: float = 1e-12
    high_correlation_threshold: float = 0.995
    warmup_calendar_days: Optional[int] = None
    ic_acceptance_threshold: float = 0.5
    ic_acceptance_horizon: int = 1

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "RecallPipelineConfig":
        config_path = Path(path).expanduser().resolve()
        with config_path.open("r", encoding="utf-8-sig") as stream:
            payload = json.load(stream)
        if not isinstance(payload, dict):
            raise ValueError("Pipeline configuration must be a JSON object")

        pipeline_values = payload.get(
            "recall_pipeline", payload.get("factor_pipeline", payload.get("pipeline", {}))
        )
        if not isinstance(pipeline_values, dict):
            raise ValueError("recall_pipeline must be a JSON object")
        backtest_values = {
            key: value
            for key, value in payload.items()
            if key not in {"pipeline", "factor_pipeline", "recall_pipeline"}
        }
        backtest = BacktestConfig.from_dict(backtest_values)
        backtest.resolve_paths(config_path.parent)

        output_root = pipeline_values.get("output_root", "../output/recall_pipeline")
        output_path = Path(output_root).expanduser()
        if not output_path.is_absolute():
            output_path = (config_path.parent / output_path).resolve()
        external_inputs = pipeline_values.get("external_inputs", [])
        if isinstance(external_inputs, list):
            external_inputs = [
                str(
                    (config_path.parent / Path(item).expanduser()).resolve()
                    if not Path(item).expanduser().is_absolute()
                    else Path(item).expanduser().resolve()
                )
                for item in external_inputs
            ]

        allowed = {
            "pipeline_id",
            "factors",
            "factor_workers",
            "forward_horizons",
            "factor_quantile",
            "neutralization",
            "minimum_cross_section",
            "minimum_listing_sessions",
            "candidate_per_factor",
            "max_merged_candidates",
            "top_n",
            "maximum_position_weight",
            "target_invested_weight",
            "selection_model",
            "allocation_model",
            "selection_factor_scope",
            "rough_rank_published",
            "fine_rank_published",
            "position_published",
            "external_inputs",
            "baseline_catalog_root",
            "exact_duplicate_tolerance",
            "high_correlation_threshold",
            "warmup_calendar_days",
            "ic_acceptance_threshold",
            "ic_acceptance_horizon",
        }
        unknown = sorted(set(pipeline_values) - allowed - {"output_root"})
        if unknown:
            raise ValueError(f"Unknown recall_pipeline options: {unknown}")
        options = {key: value for key, value in pipeline_values.items() if key in allowed}
        if "output_root" in options:
            del options["output_root"]
        if "external_inputs" in options:
            options["external_inputs"] = external_inputs
        if "baseline_catalog_root" in options and options["baseline_catalog_root"]:
            baseline_path = Path(options["baseline_catalog_root"]).expanduser()
            if not baseline_path.is_absolute():
                baseline_path = (config_path.parent / baseline_path).resolve()
            options["baseline_catalog_root"] = str(baseline_path)
        result = cls(backtest=backtest, output_root=str(output_path), **options)
        result.validate()
        return result

    def validate(self) -> None:
        for field_name in ("rough_rank_published", "fine_rank_published", "position_published"):
            if type(getattr(self, field_name)) is not bool:
                raise ValueError(f"{field_name} must be boolean")
        errors = self.backtest.validate()
        if errors:
            raise ValueError(f"Invalid backtest settings: {errors}")
        if not self.pipeline_id or Path(self.pipeline_id).name != self.pipeline_id:
            raise ValueError("pipeline_id must be a non-empty single directory name")
        if not self.factors:
            raise ValueError("At least one factor must be configured")
        if not isinstance(self.factor_workers, int) or self.factor_workers < 1:
            raise ValueError("factor_workers must be a positive integer")
        for index, specification in enumerate(self.factors):
            if not isinstance(specification, dict) or not (
                specification.get("type") or specification.get("script")
            ):
                raise ValueError(
                    f"Factor specification {index} must contain a type or recall script"
                )
            specification = normalize_recall_release(specification)
            self.factors[index] = specification
            script = specification.get("script")
            if script is not None and (
                not isinstance(script, str) or not re.fullmatch(r"recall_[A-Za-z0-9_]+", script)
            ):
                raise ValueError(
                    f"Recall strategy script {script!r} must start with recall_ and be a Python module under src/recall"
                )
            # Frozen routes are identified by their catalog name and version.
            params = specification.get("params", {})
            frozen = (
                isinstance(params, dict)
                and params.get("candidate_source") == "baseline_catalog"
                and specification.get("status") == "published"
                and self.baseline_catalog_root
                and specification.get("name")
            )
            if (
                script is not None
                and not frozen
                and not (Path(__file__).resolve().parents[2] / "recall" / f"{script}.py").is_file()
            ):
                raise ValueError(f"Factor recall script {script!r} does not exist under src/recall")
            candidate_quantile = specification.get("candidate_quantile")
            if candidate_quantile is not None and (
                not isinstance(candidate_quantile, (int, float)) or not 0 < candidate_quantile <= 1
            ):
                raise ValueError(
                    f"Factor {specification.get('name', script)!r} candidate_quantile must be in (0, 1]"
                )
            candidate_limit = specification.get("candidate_limit")
            if candidate_limit is not None and (
                not isinstance(candidate_limit, int) or candidate_limit <= 0
            ):
                raise ValueError(
                    f"Factor {specification.get('name', script)!r} candidate_limit must be positive"
                )
            status = specification.get("status", "exploratory")
            if not isinstance(status, str) or status not in {"exploratory", "published"}:
                raise ValueError(
                    f"Factor {specification.get('name', specification.get('type', script))!r} status "
                    "must be exploratory or published"
                )
            if status == "published":
                version = specification.get("version")
                if not isinstance(version, str) or not re.fullmatch(
                    r"[A-Za-z0-9][A-Za-z0-9_.-]*", version
                ):
                    raise ValueError(
                        f"Published factor {specification.get('name', specification.get('type', script))!r} "
                        "must define a safe version such as 1.0.0"
                    )
                release = specification.get("release")
                if not isinstance(release, dict):
                    raise ValueError(
                        f"Published factor {specification.get('name', specification.get('type', script))!r} "
                        "must include a release record"
                    )
                released_at = release.get("released_at")
                try:
                    date.fromisoformat(released_at)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Published factor {specification.get('name', specification.get('type', script))!r} "
                        "release.released_at must be an ISO date"
                    ) from exc
                for field_name in ("approved_by", "evidence"):
                    value = release.get(field_name)
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(
                            f"Published factor {specification.get('name', specification.get('type', script))!r} "
                            f"release.{field_name} must be a non-empty string"
                        )
        if not self.forward_horizons or any(
            not isinstance(value, int) or value <= 0 for value in self.forward_horizons
        ):
            raise ValueError("forward_horizons must contain positive trading-session counts")
        if not 0 < self.factor_quantile < 0.5:
            raise ValueError("factor_quantile must be between 0 and 0.5")
        if self.neutralization not in {
            "none",
            "market_cap",
            "industry",
            "market_cap_and_industry",
        }:
            raise ValueError(
                "neutralization must be none, market_cap, industry, or market_cap_and_industry"
            )
        if self.minimum_cross_section < 3:
            raise ValueError("minimum_cross_section must be at least 3")
        if self.minimum_listing_sessions < 0:
            raise ValueError("minimum_listing_sessions must be non-negative")
        if (
            type(self.max_merged_candidates) is not int
            or not 1 <= self.max_merged_candidates <= DEFAULT_MERGED_CAP
        ):
            raise ValueError(f"max_merged_candidates must be within 1..{DEFAULT_MERGED_CAP}")
        if self.candidate_per_factor <= 0 or self.top_n <= 0:
            raise ValueError("candidate_per_factor and top_n must be positive")
        if not 0 < self.maximum_position_weight <= 1:
            raise ValueError("maximum_position_weight must be in (0, 1]")
        if not 0 <= self.target_invested_weight <= 1:
            raise ValueError("target_invested_weight must be in [0, 1]")
        if not 0 <= self.exact_duplicate_tolerance < 1:
            raise ValueError("exact_duplicate_tolerance must be in [0, 1)")
        if not 0 < self.high_correlation_threshold <= 1:
            raise ValueError("high_correlation_threshold must be in (0, 1]")
        if not isinstance(self.selection_factor_scope, str) or self.selection_factor_scope not in {
            "published",
            "exploratory",
            "all",
        }:
            raise ValueError("selection_factor_scope must be published, exploratory, or all")
        if not isinstance(self.external_inputs, list) or any(
            not isinstance(path, str) or not path.strip() for path in self.external_inputs
        ):
            raise ValueError("external_inputs must be a list of file paths")
        if self.warmup_calendar_days is not None and self.warmup_calendar_days < 0:
            raise ValueError("warmup_calendar_days must be non-negative")
        if not isinstance(self.ic_acceptance_threshold, (int, float)):
            raise ValueError("ic_acceptance_threshold must be numeric")
        if not 0 < float(self.ic_acceptance_threshold) <= 1:
            raise ValueError("ic_acceptance_threshold must be in (0, 1]")
        if not isinstance(self.ic_acceptance_horizon, int) or self.ic_acceptance_horizon <= 0:
            raise ValueError("ic_acceptance_horizon must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        result = self.backtest.to_dict()
        result["recall_pipeline"] = {
            "pipeline_id": self.pipeline_id,
            "output_root": self.output_root,
            "factors": self.factors,
            "factor_workers": self.factor_workers,
            "forward_horizons": self.forward_horizons,
            "factor_quantile": self.factor_quantile,
            "neutralization": self.neutralization,
            "minimum_cross_section": self.minimum_cross_section,
            "minimum_listing_sessions": self.minimum_listing_sessions,
            "candidate_per_factor": self.candidate_per_factor,
            "top_n": self.top_n,
            "max_merged_candidates": self.max_merged_candidates,
            "maximum_position_weight": self.maximum_position_weight,
            "target_invested_weight": self.target_invested_weight,
            "selection_model": self.selection_model,
            "allocation_model": self.allocation_model,
            "selection_factor_scope": self.selection_factor_scope,
            "rough_rank_published": self.rough_rank_published,
            "fine_rank_published": self.fine_rank_published,
            "position_published": self.position_published,
            "external_inputs": self.external_inputs,
            "baseline_catalog_root": self.baseline_catalog_root,
            "exact_duplicate_tolerance": self.exact_duplicate_tolerance,
            "high_correlation_threshold": self.high_correlation_threshold,
            "warmup_calendar_days": self.warmup_calendar_days,
            "ic_acceptance_threshold": self.ic_acceptance_threshold,
            "ic_acceptance_horizon": self.ic_acceptance_horizon,
        }
        return result

    def factor_status(self, specification: dict[str, Any]) -> str:
        """Return the configured lifecycle status, defaulting old entries to exploratory."""
        return normalize_recall_release(specification).get("status", "exploratory")

    @property
    def start_date(self) -> date:
        return self.backtest.start_date

    @property
    def end_date(self) -> date:
        return self.backtest.end_date
