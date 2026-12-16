"""Application service for running a configured Atropos backtest.

The service layer owns dependency wiring and execution.  CLI parsing stays in
``backtest.run`` so library callers do not depend on argparse or process exit
behavior.
"""

import logging

from ..config import BacktestConfig
from .reporting import write_run_artifacts
from .validation import load_prediction_source, validate_data_source
from .factory import build_model_strategy, build_runtime

logger = logging.getLogger(__name__)


def run_backtest(config: BacktestConfig, strategy=None) -> dict:
    """Run a full backtest with the given configuration.

    Args:
        config: BacktestConfig instance
        strategy: optional Strategy instance (if None, must be set via config)

    Returns:
        dict with keys: results, report_path, context
    """
    errors = config.validate()
    if errors:
        raise ValueError(f"Invalid configuration: {errors}")

    # Load the prediction table before scanning thousands of bar files.  This
    # fails fast on an unaudited timing contract and prevents an expensive
    # data validation pass from giving a misleading impression that the run
    # is ready for execution.
    prediction_source = None
    if strategy is None and config.strategy_config:
        strategy_type = config.strategy_config.get("type", "ModelBasedStrategy")
        if strategy_type in {"ModelBasedStrategy", "model", "model_based"}:
            prediction_source = load_prediction_source(config)

    # Build the shared runtime once. All runners use the same execution,
    # portfolio, and risk construction rules through this factory.
    runtime = build_runtime(config)
    data_source = runtime.data_source
    portfolio = runtime.portfolio
    broker = runtime.broker

    # Validate data before starting the simulation.
    data_source, _ = validate_data_source(config, data_source=data_source)

    # 4. Resolve the strategy declared in JSON when the caller did not pass
    # one explicitly.  This makes ``run.py`` and the model-specific runner
    # follow the same configuration contract.
    if strategy is None and config.strategy_config:
        strategy_cfg = config.strategy_config
        strategy_type = strategy_cfg.get("type", "ModelBasedStrategy")
        if strategy_type in {"ModelBasedStrategy", "model", "model_based"}:
            pred_source = prediction_source or load_prediction_source(config)
            strategy = build_model_strategy(config, pred_source, data_source)
        else:
            raise ValueError(f"Unknown strategy type: {strategy_type}")

    # 5. Engine
    engine = runtime.engine
    if strategy is not None:
        engine.set_strategy(strategy)

    # A checkpoint can be used both for periodic saves and for resuming. The
    # resume file is loaded only after all dependencies have been wired.
    resume_path = getattr(config, "resume_checkpoint_path", None)
    if resume_path:
        logger.info("Resuming from checkpoint: %s", resume_path)
        engine.load_checkpoint(resume_path)
        report = engine.reconcile_checkpoint(
            {
                **portfolio.reconciliation_snapshot(),
                **broker.reconciliation_snapshot(),
            }
        )
        if not report.is_consistent:
            raise ValueError(f"Checkpoint reconciliation failed: {report.issues}")

    # 5. Run
    logger.info(f"Backtest period: {config.start_date} -> {config.end_date}")
    context = engine.run()

    # 6. Results
    results = engine.get_results()
    logger.info(f"Backtest complete: {context.stop_reason}")

    nav_values = [v for _, v in context.nav_series]
    if nav_values:
        final_value = nav_values[-1]
        total_return = final_value / config.initial_cash - 1
        logger.info(f"Final NAV: {final_value:,.0f} CNY")
        logger.info(f"Total Return: {total_return:.2%}")

    # 7. Report
    report_path = write_run_artifacts(config, results, context)
    if report_path:
        logger.info("Report saved to %s", report_path)

    return {
        "results": results,
        "report_path": report_path,
        "context": context,
    }
