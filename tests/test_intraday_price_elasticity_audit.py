from datetime import date
from collections import deque

import numpy as np
import pytest

from backtest.recall_pipeline.intraday_price_elasticity_audit import (
    MIN_OBSERVATIONS,
    SLOT_INDEX,
    _append_history_amounts,
    _correlation,
    _fixed_window_return,
    _market_proxy_matrix,
    _has_minimum_observations,
    _ols_slope,
    _parse_rows,
)


def _record(*, duplicate=False, zero_returns=False, missing_first=False):
    rows = []
    for slot in SLOT_INDEX:
        op = 10.0
        close = 10.01 if not zero_returns else 10.0
        if slot == "1456":
            close = 10.5
        if missing_first and slot == "0931":
            continue
        rows.append([f"20250102{slot}00", op, close, close, op, 1, 100.0])
    if duplicate:
        rows.append(["20250102093100", 10.0, 10.01, 10.01, 10.0, 1, 100.0])
    return {
        "i": {
            "trade_date": "20250102",
            "feature_frequency": "daily",
            "feature_cutoff": "after_close",
            "front_adjusted": False,
            "adjustment_basis_uses_future_actions": False,
        },
        "d": rows,
    }


def test_ols_slope_uses_centered_population_formula():
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    r = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])
    assert _ols_slope(x, r) == pytest.approx(0.1)


def test_fixed_window_return_requires_fixed_endpoints():
    parsed = _parse_rows(_record(), date(2025, 1, 2))
    assert _fixed_window_return(parsed) == pytest.approx(np.log(10.5 / 10.0))
    missing = _parse_rows(_record(missing_first=True), date(2025, 1, 2))
    assert _fixed_window_return(missing) is None


def test_duplicate_minute_rejects_security_day_and_history_entry():
    parsed = _parse_rows(_record(duplicate=True), date(2025, 1, 2))
    assert parsed["duplicate_any"] is True
    assert parsed["complete"] is False
    assert parsed["valid"][SLOT_INDEX["0931"]] == np.False_
    assert parsed["valid"][SLOT_INDEX["0932"]] == np.True_
    history = deque(maxlen=20)
    _append_history_amounts(history, parsed["amounts"], parsed["duplicate_any"])
    assert np.isfinite(history[0]).sum() == 0


def test_zero_return_variance_is_not_a_correlation():
    assert _correlation(np.arange(3.0), np.ones(3)) is None
    parsed = _parse_rows(_record(zero_returns=True), date(2025, 1, 2))
    assert np.std(parsed["returns"][parsed["valid"]], ddof=1) > 0


def test_empty_score_pool_has_a_two_dimensional_market_matrix():
    matrix = _market_proxy_matrix([])
    assert matrix.shape == (0, 236)


@pytest.mark.parametrize("count", [MIN_OBSERVATIONS - 1, MIN_OBSERVATIONS, MIN_OBSERVATIONS + 1])
def test_observation_boundary_is_explicit(count):
    assert _has_minimum_observations(count) is (count >= MIN_OBSERVATIONS)
