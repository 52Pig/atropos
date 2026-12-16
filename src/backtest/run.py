"""CLI entry point for Atropos backtesting.

The public ``run_backtest`` service lives in ``backtest.application.backtest``.
It is re-exported here for backwards compatibility with existing callers.
"""

import argparse
import logging
import sys

from .config import BacktestConfig
from .application.backtest import run_backtest
from .application.factory import build_data_source
from .application.validation import inspect_data_source, load_prediction_source

logger = logging.getLogger(__name__)


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Atropos - A-Share Quantitative Backtesting System"
    )
    parser.add_argument("--config", "-c", required=True, help="Path to JSON configuration file")
    parser.add_argument("--output", "-o", help="Override output directory")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate data and exit without running backtest",
    )
    parser.add_argument(
        "--resume", metavar="CHECKPOINT", help="Resume the backtest from a checkpoint file"
    )

    args = parser.parse_args()
    _setup_logging(args.verbose)

    logger.info("=" * 50)
    logger.info("  Atropos - A-Share Quantitative Backtesting")
    logger.info("=" * 50)

    config = BacktestConfig.from_json(args.config)
    if args.output:
        config.output_dir = args.output
    if args.resume:
        config.resume_checkpoint_path = args.resume

    if args.validate_only:
        config_errors = config.validate()
        if config_errors:
            raise ValueError(f"Invalid configuration: {config_errors}")
        if config.predictions_csv and config.strategy_config:
            strategy_type = config.strategy_config.get("type", "ModelBasedStrategy")
            if strategy_type in {"ModelBasedStrategy", "model", "model_based"}:
                pred_source = load_prediction_source(config)
                logger.info("Prediction validation passed: %s", pred_source.stats())
        data_source, symbols, report = inspect_data_source(
            config, data_source=build_data_source(config)
        )
        if not symbols:
            logger.error("No bar data symbols are available for the configured universe")
            sys.exit(1)
        logger.info(
            "Validation summary: symbols=%d, validated=%d, skipped=%d, errors=%d, warnings=%d",
            report.stats.get("total_symbols", 0),
            report.stats.get("validated_symbols", 0),
            report.stats.get("skipped_empty_symbols", 0),
            len(report.errors),
            len(report.warnings),
        )
        logger.info("Warning categories: %s", report.stats.get("warning_categories", {}))
        if report.is_valid:
            logger.info("All data validation checks passed!")
        else:
            logger.error("Data validation found errors:")
            for e in report.errors[:20]:
                logger.error(f"  ERROR: {e}")
            if len(report.errors) > 20:
                logger.error("  ... %d more errors", len(report.errors) - 20)
        for w in report.warnings[:20]:
            logger.warning(f"  WARNING: {w}")
        if len(report.warnings) > 20:
            logger.warning("  ... %d more warnings", len(report.warnings) - 20)
        if not report.is_valid:
            sys.exit(1)
        return

    try:
        run_backtest(config)
    except Exception as e:
        logger.error(f"Backtest failed: {e}", exc_info=args.verbose)
        sys.exit(1)


if __name__ == "__main__":
    main()
