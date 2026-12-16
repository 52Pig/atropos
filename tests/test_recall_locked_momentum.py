from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from backtest.recall_pipeline.data import MemoryDataSource
from backtest.recall_pipeline.factor_compute import compute_factor_matrix
from backtest.recall_pipeline.factors import build_factors
from backtest.recall_pipeline.point_in_time import PointInTimeDataSource
from recall.recall_locked_momentum import LockedMomentum


def test_locked_discount_and_amount_rank():
    high, low, amount, prices = np.full((4, 62, 4), 10.0)
    high[:] = 11
    high[61, 0] = 10
    prices[61, 0] = 11
    amount[:, 2] = 50
    amount[-1, 3] = np.nan
    scores = LockedMomentum.scores(high, low, amount, prices)
    assert scores[1] - scores[0] == pytest.approx(0.08)
    assert scores[2] - scores[1] == pytest.approx(0.075)
    assert np.isnan(scores[3])
    high[3:7, 0] = 10
    prices[3:7, 0] = 10 * 1.1 ** np.arange(1, 5)
    assert LockedMomentum.scores(high, low, amount, prices)[0] == pytest.approx(-0.24)


def test_locked_momentum_point_in_time_and_vectorized_agree():
    days = [date(2021, 1, 1) + timedelta(days=i) for i in range(66)]
    symbols = ["000001", "000002", "000003", "000300"]
    panel = np.tile([10.0, 11, 9, 10, 200, 2000, 1, 10], (66, 4, 1))
    panel[:, 1, 5] = 3000
    panel[60, 1, 6] = 1.05
    panel[40, 2, :] = np.nan
    backend = SimpleNamespace(
        _file_map={}, get_listing_date=lambda s: None, get_delisting_date=lambda s: None
    )
    memory = MemoryDataSource(backend, symbols, days, panel)
    factor = build_factors([{"script": "recall_locked_momentum", "name": "locked_momentum_60_20"}])[
        0
    ]
    assert isinstance(factor, LockedMomentum)
    day = days[61]
    view = PointInTimeDataSource(memory, day)
    scores = factor.compute(symbols[:-1], day, view)
    matrix = compute_factor_matrix(memory, factor)
    assert np.isnan(matrix[:61]).all()
    assert np.isnan(matrix[61, 2:]).all()
    np.testing.assert_allclose(matrix[61, :3], list(scores.values()), equal_nan=True)
    assert scores["000002"] == pytest.approx(np.log(1.05) + 0.075)
    panel[62:] = np.nan
    truncated = compute_factor_matrix(memory, factor)
    np.testing.assert_allclose(truncated[:62], matrix[:62], equal_nan=True)
    assert np.isnan(truncated[62:]).all()
    assert factor.compute(symbols, days[60], view) == {}
