import numpy as np

from backtest.recall_pipeline.market_panic_resilience_audit import (
    _q95_leave_one_out,
    _quantile,
    _rank_descending,
)
from recall.recall_market_panic_resilience import _beta_and_adjusted_sd, market_pressure_z


def test_linear_quantile_and_leave_one_out_are_deterministic():
    values = np.arange(1.0, 31.0)

    assert np.isclose(_quantile(values, 0.95), 28.55)
    max_change, max_relative, median_change = _q95_leave_one_out(values)
    assert max_change > 0
    assert np.isclose(max_relative, max_change / 28.55)
    assert median_change > 0


def test_beta_uses_paired_observations_and_requires_minimum_count():
    market = np.linspace(-0.02, 0.02, 60)
    stock = (0.001 + 2.0 * market)[:, None]

    beta, _, counts = _beta_and_adjusted_sd(stock, market)

    assert counts.tolist() == [60]
    assert np.isclose(beta[0], 2.0)

    beta, _, counts = _beta_and_adjusted_sd(stock[:39], market[:39])

    assert counts.tolist() == [39]
    assert np.isnan(beta[0])


def test_candidate_ties_use_symbol_order_and_positive_scores_only():
    symbols = np.asarray(["000003", "000001", "000002", "000004"])
    scores = np.asarray([0.5, 0.5, 0.0, -0.1])

    selected = _rank_descending(scores, symbols, limit=3)

    assert symbols[selected].tolist() == ["000001", "000003"]


def test_market_pressure_z_uses_declines_for_both_current_and_history():
    history = np.asarray([-0.02, -0.01, 0.01, 0.02] * 5, dtype=float)
    historical_declines = -history
    median = np.median(historical_declines)
    mad = np.median(np.abs(historical_declines - median))

    assert np.isclose(market_pressure_z(-0.03, history), (0.03 - median) / mad)
