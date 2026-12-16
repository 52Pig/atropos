"""Validated run configuration for the Atropos application.

Supports JSON file loading, programmatic construction, and sensible defaults.
"""

import hashlib
import json
import math
import os
from dataclasses import dataclass
from datetime import date as DateType
from pathlib import Path
from typing import Optional, Union


@dataclass
class BacktestConfig:
    """All parameters for a backtest run.

    Can be constructed programmatically or loaded from JSON.
    """

    # --- Run identity ---
    name: str = "backtest"

    # --- Date range ---
    start_date: Optional[DateType] = None
    end_date: Optional[DateType] = None

    # --- Capital ---
    initial_cash: float = 10_000_000.0

    # --- Universe ---
    universe: Optional[list[str]] = None  # None = all symbols in data
    universe_filter: str = ""  # e.g., "csi800", "zz500"
    benchmark: str = "000300"  # CSI 300 index code

    # --- Data ---
    data_root: Optional[str] = None  # external directory containing market CSV files
    data_encoding: str = "utf-8"
    volume_unit: str = "auto"  # auto | shares | lots
    price_adjustment: str = "adjusted"  # raw | adjusted
    sector_data_path: Optional[str] = None
    point_in_time_fundamentals_path: Optional[str] = None
    historical_reference_path: Optional[str] = None
    corporate_actions_path: Optional[str] = None
    corporate_action_mode: str = "none"  # none | cash_only | full
    corporate_action_rights_mode: str = "subscribe"  # subscribe | reject
    prediction_timing_mode: str = (
        "after_close"  # after_close | before_open | legacy_previous_session
    )
    allow_prediction_timing_assumptions: bool = False  # diagnostic only; never use for go-live
    missing_prediction_policy: str = "halt"  # halt | hold | liquidate
    exclude_st: bool = False
    exclude_suspended: bool = True
    data_quality_exclusions_path: Optional[str] = None
    predictions_csv: Optional[str] = None
    strategy_config: Optional[dict] = None

    # --- Execution ---
    fill_model: str = "next_open"  # next_open | next_close | next_vwap
    lot_size: int = 100
    t1_settlement: bool = True

    # --- Transaction costs ---
    stamp_tax_rate: float = 0.0005  # 0.05% on SELL only
    commission_rate: float = 0.00025  # 0.025%
    min_commission: float = 5.0  # CNY
    transfer_fee_rate: float = 0.00001  # 0.001%
    slippage_bps: float = 0.5  # bps
    slippage_model: str = "fixed"  # fixed | volume_based
    slippage_impact_factor: float = 0.10
    max_participation_rate: float = 0.05  # max % of daily volume filled
    max_pending_sessions: int = 1  # day orders expire after first attempt

    # --- Portfolio ---
    rebalance_frequency: str = "monthly"  # daily | weekly | monthly | quarterly
    max_position_pct: float = 0.10
    max_sector_pct: float = 0.30
    position_sizing_buffer: float = 0.90  # reserve room for next-bar gap and lot rounding
    long_only: bool = True

    # --- Factor model ---
    factor_names: Optional[list[str]] = None  # None = use all registered
    factor_weighting: str = "equal"  # equal | ic_weighted | icir_weighted
    neutralization: Optional[list[str]] = None  # ["sector", "size"]
    risk_aversion: float = 1.0  # for mean-variance optimizer

    # --- Risk limits ---
    max_drawdown_stop: float = 0.20  # 0 = disabled
    max_leverage: float = 1.0

    # --- Output ---
    output_dir: str = "./output/end_to_end_backtests"
    checkpoint_path: Optional[str] = None
    checkpoint_every_sessions: int = 1
    resume_checkpoint_path: Optional[str] = None
    generate_report: bool = True
    generate_plots: bool = True

    @classmethod
    def from_json(cls, path: str, *, resolve_relative_paths: bool = True) -> "BacktestConfig":
        """Load configuration from a JSON file."""
        # Accept UTF-8 files produced by both Python and Windows PowerShell
        # (the latter commonly writes a BOM).
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        config = cls.from_dict(data)
        if resolve_relative_paths:
            config.resolve_paths(Path(path).resolve().parent)
        return config

    _PATH_FIELDS = (
        "data_root",
        "sector_data_path",
        "point_in_time_fundamentals_path",
        "historical_reference_path",
        "corporate_actions_path",
        "data_quality_exclusions_path",
        "predictions_csv",
        "output_dir",
        "checkpoint_path",
        "resume_checkpoint_path",
    )

    def resolve_paths(self, base_dir: Union[str, Path]) -> "BacktestConfig":
        """Resolve configured relative paths against ``base_dir`` in place.

        JSON configurations are portable when their relative inputs and
        outputs are anchored to the configuration file rather than the
        caller's current working directory. Absolute paths remain unchanged.
        Programmatically constructed configurations are unaffected unless this
        method is called explicitly.
        """
        root = Path(base_dir).expanduser().resolve()
        for field_name in self._PATH_FIELDS:
            value = getattr(self, field_name)
            if not value:
                continue
            path = Path(value).expanduser()
            if not path.is_absolute():
                setattr(self, field_name, str((root / path).resolve()))
        return self

    @classmethod
    def from_dict(cls, data: dict) -> "BacktestConfig":
        """Construct from a dictionary, converting date strings."""
        config = cls()

        for key, value in data.items():
            if key == "start_date" and isinstance(value, str):
                config.start_date = DateType.fromisoformat(value)
            elif key == "end_date" and isinstance(value, str):
                config.end_date = DateType.fromisoformat(value)
            elif key == "strategy":
                config.strategy_config = value
            elif hasattr(config, key):
                setattr(config, key, value)

        return config

    def to_dict(self) -> dict:
        """Serialize to a dictionary."""
        result = {}
        for field_name in self.__dataclass_fields__:
            value = getattr(self, field_name)
            if field_name == "strategy_config":
                if value is not None:
                    result["strategy"] = value
                continue
            if isinstance(value, DateType):
                result[field_name] = value.isoformat()
            else:
                result[field_name] = value
        return result

    def fingerprint_dict(self) -> dict:
        """Return only simulation inputs used for reproducibility checks."""
        result = self.to_dict()
        # Output and restart controls must not make an otherwise identical
        # simulation appear incompatible with its checkpoint.
        for key in (
            "name",
            "output_dir",
            "checkpoint_path",
            "resume_checkpoint_path",
            "generate_report",
            "generate_plots",
        ):
            result.pop(key, None)
        return result

    def fingerprint(self) -> str:
        payload = json.dumps(self.fingerprint_dict(), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def save_json(self, path: str) -> None:
        """Save configuration to a JSON file."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False, default=str)

    def validate(self) -> list[str]:
        """Validate configuration and return list of issues."""
        errors = []
        if not isinstance(self.name, str) or not self.name.strip():
            errors.append("name must be a non-empty string")
        if self.start_date is None:
            errors.append("start_date is required")
        if self.end_date is None:
            errors.append("end_date is required")
        if self.start_date and self.end_date and self.start_date > self.end_date:
            errors.append("start_date must be before end_date")
        if not math.isfinite(self.initial_cash) or self.initial_cash <= 0:
            errors.append("initial_cash must be positive")
        if not self.data_root:
            errors.append("data_root must point to an external market-data directory")
        if self.lot_size <= 0:
            errors.append("lot_size must be positive")
        if self.volume_unit not in {"auto", "shares", "lots"}:
            errors.append("volume_unit must be one of: auto, shares, lots")
        if self.price_adjustment not in {"raw", "adjusted"}:
            errors.append("price_adjustment must be raw or adjusted")
        if self.corporate_action_mode not in {"none", "cash_only", "full"}:
            errors.append("corporate_action_mode must be none, cash_only, or full")
        if self.corporate_action_rights_mode not in {"subscribe", "reject"}:
            errors.append("corporate_action_rights_mode must be subscribe or reject")
        if self.fill_model not in {"next_open", "next_close", "next_vwap"}:
            errors.append("fill_model must be next_open, next_close, or next_vwap")
        if self.prediction_timing_mode not in {
            "after_close",
            "before_open",
            "legacy_previous_session",
        }:
            errors.append("prediction_timing_mode is invalid")
        if not isinstance(self.allow_prediction_timing_assumptions, bool):
            errors.append("allow_prediction_timing_assumptions must be boolean")
        if self.missing_prediction_policy not in {"halt", "hold", "liquidate"}:
            errors.append("missing_prediction_policy must be halt, hold, or liquidate")
        if self.price_adjustment == "adjusted" and self.corporate_action_mode == "full":
            errors.append(
                "full corporate actions require raw prices; adjusted prices would be double-counted"
            )
        if self.slippage_model not in {"fixed", "volume_based"}:
            errors.append("slippage_model must be fixed or volume_based")
        if (
            not math.isfinite(self.max_participation_rate)
            or not 0 < self.max_participation_rate <= 1
        ):
            errors.append("max_participation_rate must be in (0, 1]")
        if not isinstance(self.max_pending_sessions, int) or self.max_pending_sessions < 1:
            errors.append("max_pending_sessions must be at least 1")
        if (
            not isinstance(self.checkpoint_every_sessions, int)
            or self.checkpoint_every_sessions < 1
        ):
            errors.append("checkpoint_every_sessions must be at least 1")
        for name in ("max_position_pct", "max_sector_pct"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 < value <= 1:
                errors.append(f"{name} must be in (0, 1]")
        if (
            not math.isfinite(self.position_sizing_buffer)
            or not 0 < self.position_sizing_buffer <= 1
        ):
            errors.append("position_sizing_buffer must be in (0, 1]")
        if not math.isfinite(self.max_leverage) or self.max_leverage <= 0:
            errors.append("max_leverage must be positive")
        if not math.isfinite(self.max_drawdown_stop) or not 0 <= self.max_drawdown_stop < 1:
            errors.append("max_drawdown_stop must be in [0, 1)")
        if not math.isfinite(self.slippage_bps) or self.slippage_bps < 0:
            errors.append("slippage_bps must be finite and non-negative")
        if not math.isfinite(self.slippage_impact_factor) or self.slippage_impact_factor < 0:
            errors.append("slippage_impact_factor must be finite and non-negative")
        for name in ("stamp_tax_rate", "commission_rate", "transfer_fee_rate"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                errors.append(f"{name} must be finite and non-negative")
        if self.min_commission < 0 or not math.isfinite(self.min_commission):
            errors.append("min_commission must be finite and non-negative")
        if self.strategy_config is not None:
            if not isinstance(self.strategy_config, dict):
                errors.append("strategy must be a JSON object")
            else:
                top_k = self.strategy_config.get("top_k", 50)
                if not isinstance(top_k, int) or top_k <= 0:
                    errors.append("strategy.top_k must be a positive integer")
                frequency = self.strategy_config.get("rebalance_frequency", "daily")
                if frequency not in {"daily", "weekly", "monthly", "quarterly"}:
                    errors.append("strategy.rebalance_frequency is invalid")
                weighting = self.strategy_config.get("weighting", "equal")
                if weighting not in {"equal", "alpha_proportional"}:
                    errors.append("strategy.weighting is invalid")
        return errors
