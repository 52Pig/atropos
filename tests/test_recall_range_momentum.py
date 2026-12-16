from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from backtest.recall_pipeline.data import MemoryDataSource
from backtest.recall_pipeline.factor_compute import compute_factor_matrix
from backtest.recall_pipeline.factors import build_factors
from backtest.recall_pipeline.point_in_time import PointInTimeDataSource
from recall.recall_range_momentum import RangeMomentum


def test_range_momentum_signal_cutoff_and_missing_sessions():
    days = [date(2021, 1, 1) + timedelta(days=i) for i in range(66)]
    symbols = ["000001", "000002", "000003", "000004", "000300"]
    panel = np.tile([10.0, 11, 9, 10, 200, 2000, 1, 10], (66, 5, 1))
    panel[:, 1, 1] = 12
    panel[59, 1, 3] = 11
    panel[59, 2, 6] = 2
    panel[5, 3, :] = np.nan
    panel[:, 4, 1] = 99
    backend = SimpleNamespace(
        _file_map={}, get_listing_date=lambda s: None, get_delisting_date=lambda s: None
    )
    memory = MemoryDataSource(backend, symbols, days, panel)
    factor = build_factors([{"script": "recall_range_momentum", "name": "range_momentum_60_20"}])[0]
    assert isinstance(factor, RangeMomentum)
    view = PointInTimeDataSource(memory, days[60])
    scores = factor.compute(symbols[:-1], days[60], view)
    matrix = compute_factor_matrix(memory, factor)
    assert np.isnan(matrix[:60]).all()
    assert np.isnan(matrix[60, 3:]).all()
    np.testing.assert_allclose(matrix[60, :4], list(scores.values()), equal_nan=True)
    assert scores["000001"] == pytest.approx((1.5 + 1.5 + 1) / 9)
    assert scores["000002"] == pytest.approx((3 + 3 + 2) / 9)
    assert scores["000003"] == pytest.approx((1.5 + 1.5 + 3) / 9)
    assert "000004" not in factor.preprocess(scores)
    panel[61:, :, :] = np.nan
    truncated = compute_factor_matrix(memory, factor)
    np.testing.assert_allclose(truncated[:61], matrix[:61], equal_nan=True)
    assert np.isnan(truncated[61:]).all()


def test_range_momentum_excludes_invalid_input_and_uses_todays_range():
    bars = np.full((5, 61, 3), 10.0)
    bars[1, :, :] = 11
    bars[2, :, :] = 9
    bars[0, 40, 2] = 0
    bars[1, -1, 1] = 13
    values = RangeMomentum.scores(*bars)
    assert values[1] > values[0] and np.isnan(values[2])
