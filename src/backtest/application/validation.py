"""Input loading and validation shared by supported application entry points."""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

from ..config import BacktestConfig
from market_data.csv_source import CsvDataSource
from market_data.prediction_source import PredictionDataSource
from market_data.validator import DataValidator, ValidationReport
from .factory import build_data_source

logger = logging.getLogger(__name__)


def load_prediction_source(config: BacktestConfig) -> PredictionDataSource:
    """Load the configured prediction table using the run timing contract."""
    if not config.predictions_csv:
        raise ValueError("predictions_csv is required for a prediction-driven run")
    return PredictionDataSource(
        config.predictions_csv,
        timing_mode=config.prediction_timing_mode,
        allow_timing_assumptions=config.allow_prediction_timing_assumptions,
    ).load()


def validate_data_source(
    config: BacktestConfig,
    *,
    data_source: Optional[CsvDataSource] = None,
) -> Tuple[CsvDataSource, ValidationReport]:
    """Validate the configured universe or raise with a concise error."""
    source, symbols, report = inspect_data_source(config, data_source=data_source)
    if not symbols:
        raise ValueError("No bar data symbols are available for the configured universe")
    if not report.is_valid:
        raise ValueError(f"Data validation failed: {report.errors[:20]}")
    return source, report


def inspect_data_source(
    config: BacktestConfig,
    *,
    data_source: Optional[CsvDataSource] = None,
) -> Tuple[CsvDataSource, List[str], ValidationReport]:
    """Collect validation results without deciding how a CLI presents them."""
    source = data_source or build_data_source(config)
    symbols = source.available_symbols()
    if config.universe:
        symbols = [symbol for symbol in symbols if symbol in config.universe]
    logger.info("Universe: %d symbols", len(symbols))
    report = DataValidator(strict=True).validate_source(
        source, symbols, config.start_date, config.end_date
    )
    config._data_validation_report = {
        **report.stats,
        "error_count": len(report.errors),
        "warning_count": len(report.warnings),
        "warning_samples": report.warnings[:20],
    }
    if report.is_valid:
        logger.info(
            "Data validation passed for %d symbols", report.stats.get("validated_symbols", 0)
        )
    return source, symbols, report
