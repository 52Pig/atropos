"""End-to-end model-based backtest runner.

Consumes prediction exports from Hephaestus-Forge and simulates their use in
the event-driven backtest engine.

Usage:
    python -m backtest.model_backtest \\
        --config config/model_backtest.json \\
        --predictions D:/path/to/predictions.csv

Or programmatically:
    from backtest.model_backtest import run_model_backtest
    results = run_model_backtest(config, predictions_csv="all_predictions.csv")
"""

import argparse
import logging
import sys
from typing import Optional

from backtest.config import BacktestConfig
from market_data.prediction_source import PredictionDataSource
from backtest.application.factory import build_data_source, build_model_strategy, build_runtime
from backtest.application.reporting import write_run_artifacts
from backtest.application.validation import validate_data_source

logger = logging.getLogger(__name__)


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def run_model_backtest(
    config: BacktestConfig,
    predictions_csv: Optional[str] = None,
    prediction_source: Optional[PredictionDataSource] = None,
) -> dict:
    """Run a model-based backtest.

    Args:
        config: BacktestConfig instance
        predictions_csv: path to all_predictions.csv (mutually exclusive with prediction_source)
        prediction_source: pre-built PredictionDataSource (mutually exclusive with predictions_csv)

    Returns:
        dict with keys: results, report_path, context, prediction_stats
    """
    errors = config.validate()
    if errors:
        raise ValueError(f"Invalid configuration: {errors}")

    # 1. Load prediction source
    if prediction_source is not None:
        pred_source = prediction_source
    elif predictions_csv is not None:
        pred_source = PredictionDataSource(
            predictions_csv,
            timing_mode=config.prediction_timing_mode,
            allow_timing_assumptions=config.allow_prediction_timing_assumptions,
        ).load()
    else:
        raise ValueError("Either predictions_csv or prediction_source must be provided")

    # Every prediction row must pass the same timing contract as the strategy.
    # Do not mutate a source's mode after loading: doing so would relabel a
    # legacy source as audited without revalidating its rows.
    if getattr(pred_source, "timing_mode", None) != config.prediction_timing_mode:
        raise ValueError(
            "prediction source timing_mode does not match config: "
            f"source={getattr(pred_source, 'timing_mode', None)!r}, "
            f"config={config.prediction_timing_mode!r}; reload the source with the configured mode"
        )
    if config.prediction_timing_mode != "legacy_previous_session" and not getattr(
        pred_source, "strict_timing", False
    ):
        raise ValueError(
            "non-legacy prediction timing requires a source loaded with strict_timing=True; "
            "do not relabel a legacy prediction source"
        )
    stats = pred_source.stats()
    logger.info(f"Prediction data: {stats}")

    # Check date range coverage
    if not pred_source.dates:
        raise ValueError("Prediction source contains no valid prediction rows")
    pred_start, pred_end = pred_source.date_range()
    if config.start_date < pred_start:
        logger.warning(
            f"Config start {config.start_date} earlier than predictions start {pred_start}"
        )
    if config.end_date > pred_end:
        logger.warning(f"Config end {config.end_date} later than predictions end {pred_end}")

    # 2. Bar data source (for price/volume data during backtest)
    bar_source = build_data_source(config)
    available_symbols = bar_source.available_symbols()
    logger.info(f"Bar data: {len(available_symbols)} symbols available")

    # Filter universe to stocks that exist in both bar data AND predictions
    # Build clean prediction symbols (strip .SZ/.SH/.BJ suffix for matching)
    pred_stocks_raw = set(pred_source.stocks)
    pred_clean = {
        s.upper().replace(".SZ", "").replace(".SH", "").replace(".BJ", "") for s in pred_stocks_raw
    }
    available_by_clean = {
        s.upper().replace(".SZ", "").replace(".SH", "").replace(".BJ", ""): s
        for s in available_symbols
    }

    if config.universe:
        universe = [
            available_by_clean[s]
            for s in config.universe
            if s in pred_clean and s in available_by_clean
        ]
    else:
        universe = [available_by_clean[s] for s in pred_clean if s in available_by_clean]
    logger.info(
        f"Common universe: {len(universe)} stocks "
        f"(bar: {len(available_symbols)}, pred: {len(pred_stocks_raw)})"
    )

    if len(universe) < 10:
        logger.warning(
            f"Very small universe ({len(universe)} stocks). Check symbol format consistency."
        )
        logger.warning(f"  Bar data symbols (first 5): {available_symbols[:5]}")
        logger.warning(f"  Prediction symbols raw (first 5): {list(pred_stocks_raw)[:5]}")

    # Update config universe
    config.universe = universe
    validate_data_source(config, data_source=bar_source)

    # 3-4. Shared simulation components
    runtime = build_runtime(config, data_source=bar_source)

    # 5. Strategy
    strategy = build_model_strategy(config, pred_source, bar_source)

    # 6. Engine
    engine = runtime.engine
    engine.set_strategy(strategy)

    # 7. Run backtest
    logger.info(f"Backtest: {config.start_date} -> {config.end_date}")
    context = engine.run()

    # 8. Results summary
    results = engine.get_results()
    nav_values = [v for _, v in context.nav_series]
    if nav_values and nav_values[0] > 0:
        total_return = nav_values[-1] / nav_values[0] - 1
        logger.info(f"Backtest complete: {context.stop_reason}")
        logger.info(f"Final NAV: {nav_values[-1]:,.0f} CNY")
        logger.info(f"Total Return: {total_return:.2%}")
        logger.info(f"Total Trades: {len(context.trade_log)}")
    else:
        logger.warning("No NAV data produced. Check if predictions cover the date range.")

    # 9. Generate report
    report_path = write_run_artifacts(
        config,
        results,
        context,
        result_filename="backtest_results.json",
        result_payload={
            "config_name": config.name,
            "start_date": config.start_date,
            "end_date": config.end_date,
            "initial_cash": config.initial_cash,
            "prediction_stats": stats,
        },
        report_title=f"Atropos Model Backtest: {config.start_date} to {config.end_date}",
    )
    if report_path:
        logger.info("Report saved to %s", report_path)

    return {
        "results": results,
        "report_path": report_path,
        "context": context,
        "prediction_stats": stats,
    }


def main():
    parser = argparse.ArgumentParser(description="Atropos Model-Based Backtest Runner")
    parser.add_argument("--config", "-c", required=True, help="JSON config file")
    parser.add_argument("--predictions", help="Path to all_predictions.csv")
    parser.add_argument("--output", "-o", help="Override output directory")
    parser.add_argument("--verbose", "-v", action="store_true", help="Debug logging")

    args = parser.parse_args()
    setup_logging(args.verbose)

    logger.info("=" * 60)
    logger.info("  Atropos - Model-Based Backtest Runner")
    logger.info("=" * 60)

    config = BacktestConfig.from_json(args.config)

    if args.output:
        config.output_dir = args.output
    if not args.predictions:
        # BacktestConfig resolves relative paths against the JSON file.
        args.predictions = config.predictions_csv

    predictions_csv = args.predictions or config.predictions_csv
    if not predictions_csv:
        logger.error("Set predictions_csv in the config or pass --predictions")
        sys.exit(1)
    results = run_model_backtest(config, predictions_csv=predictions_csv)

    logger.info("Done.")
    return results


if __name__ == "__main__":
    main()
