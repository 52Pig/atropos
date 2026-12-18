from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np

from backtest.recall_pipeline.factor_compute import compute_factor_matrix
from recall.recall_market_panic_resilience import (
    MarketPanicResilience,
    _beta_and_adjusted_sd,
    score_cross_section,
    s3_top_beta_candidates,
)


def _returns_fixture(session_count=180, seed=20261218):
    generator = np.random.default_rng(seed)
    market_returns = generator.normal(0.0002, 0.012, session_count)
    stock_returns = np.column_stack(
        [
            0.8 * market_returns + generator.normal(0.0001, 0.009, session_count),
            1.2 * market_returns + generator.normal(0.0002, 0.011, session_count),
            1.8 * market_returns + generator.normal(0.0003, 0.015, session_count),
            generator.normal(0.0001, 0.013, session_count),
        ]
    )
    return np.column_stack([stock_returns, market_returns]), market_returns


def test_score_is_unchanged_when_future_returns_are_truncated_or_changed():
    returns, market_returns = _returns_fixture()
    signal_index = 150
    eligible = np.ones(returns.shape[1], dtype=bool)
    eligible[-1] = False

    full = score_cross_section(returns, market_returns, signal_index, eligible)
    truncated = score_cross_section(
        returns[: signal_index + 1], market_returns[: signal_index + 1], signal_index, eligible
    )
    changed_returns = returns.copy()
    changed_market = market_returns.copy()
    generator = np.random.default_rng(7)
    changed_returns[signal_index + 1 :] = generator.normal(
        0, 0.2, changed_returns[signal_index + 1 :].shape
    )
    changed_market[signal_index + 1 :] = generator.normal(
        0, 0.2, changed_market[signal_index + 1 :].shape
    )
    changed = score_cross_section(changed_returns, changed_market, signal_index, eligible)

    assert full["market_state"] == truncated["market_state"] == changed["market_state"]
    for field in ("beta", "beta_adjusted_return", "stock_decline_z", "a_score", "b_score"):
        np.testing.assert_allclose(full[field], truncated[field], equal_nan=True)
        np.testing.assert_allclose(full[field], changed[field], equal_nan=True)


def test_beta_adjusted_return_zero_is_excluded_from_both_positive_pools():
    returns, market_returns = _returns_fixture(session_count=140, seed=31)
    signal_index = 120
    market_returns[signal_index] = -0.02
    returns[signal_index, -1] = market_returns[signal_index]
    beta, _, _ = _beta_and_adjusted_sd(
        returns[signal_index - 60 : signal_index, :-1],
        market_returns[signal_index - 60 : signal_index],
    )
    returns[signal_index, 0] = beta[0] * market_returns[signal_index]
    eligible = np.ones(returns.shape[1], dtype=bool)
    eligible[-1] = False

    scored = score_cross_section(returns, market_returns, signal_index, eligible)

    assert scored["market_state"] in {"S1", "S2", "S3"}
    assert scored["beta_adjusted_return"][0] == 0.0
    assert not scored["a_pre_state_eligible"][0]
    assert not scored["b_pre_state_eligible"][0]
    assert not np.any(scored["b_pre_state_eligible"] & ~scored["a_pre_state_eligible"])


def test_s3_beta_view_only_reranks_the_original_a_top100_and_requires_positive_beta():
    scored = {
        "market_state": "S3",
        "a_score": np.asarray([0.9, 0.8, 0.7, 0.6, 0.1]),
        "beta": np.asarray([1.0, 2.0, 4.0, -0.5, 8.0]),
    }

    result = s3_top_beta_candidates(
        scored, ["000001", "000002", "000003", "000004", "000005"], limit=3
    )

    np.testing.assert_allclose(result, [1.0, 2.0, 4.0, np.nan, np.nan], equal_nan=True)


def test_s3_beta_view_is_empty_outside_extreme_market_state():
    scored = {
        "market_state": "S2",
        "a_score": np.asarray([0.9, 0.8]),
        "beta": np.asarray([1.0, 2.0]),
    }

    result = s3_top_beta_candidates(scored, ["000001", "000002"])

    assert np.isnan(result).all()


def _factor_source(panel, dates, symbols):
    source = SimpleNamespace(
        _panel=panel,
        _source=SimpleNamespace(_price_adjustment="raw"),
        _symbol_index={symbol: index for index, symbol in enumerate(symbols)},
        dates=dates,
        symbols=symbols,
    )
    source.get_universe = lambda day: symbols[:-1]
    return source


def test_vectorized_factor_scores_pass_future_pollution_test():
    returns, _ = _returns_fixture(session_count=170, seed=44)
    symbols = ["000001", "000002", "000003", "000004", "000300"]
    dates = [date(2020, 1, 2) + timedelta(days=index) for index in range(len(returns))]
    prices = np.exp(np.cumsum(returns, axis=0) + np.log(10.0))
    panel = np.full((len(dates), len(symbols), 8), np.nan, dtype=np.float64)
    panel[:, :, 0] = prices
    panel[:, :, 1] = prices * 1.01
    panel[:, :, 2] = prices * 0.99
    panel[:, :, 3] = prices
    panel[:, :, 4] = 1000
    panel[:, :, 5] = prices * 1000
    panel[:, :, 6] = 1.0
    panel[:, :, 7] = prices
    signal_index = 140

    for view in ("a", "b_nested", "s3_top_beta"):
        factor = MarketPanicResilience(view=view, name=f"test_{view}")
        full_scores = compute_factor_matrix(_factor_source(panel, dates, symbols), factor)
        truncated_scores = compute_factor_matrix(
            _factor_source(panel[: signal_index + 1], dates[: signal_index + 1], symbols), factor
        )

        altered = panel.copy()
        generator = np.random.default_rng(19)
        altered[signal_index + 1 :, :, 3] = generator.uniform(
            1.0, 100.0, altered[signal_index + 1 :, :, 3].shape
        )
        changed_scores = compute_factor_matrix(_factor_source(altered, dates, symbols), factor)

        np.testing.assert_allclose(
            full_scores[signal_index], truncated_scores[signal_index], equal_nan=True
        )
        np.testing.assert_allclose(
            full_scores[signal_index], changed_scores[signal_index], equal_nan=True
        )
