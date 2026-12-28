import numpy as np
import pytest
from backtest.recall_pipeline.n13_relative_volatility import profiles


def test_trailing_only():
    x = np.full((22, 4), 0.02)
    x[20] = [0.03, 0.04, 0.02, 0.01]
    x[8, 2] = np.nan
    r = np.array([-0.03, 0.02, 0, 0])
    trend = np.array([True, False, True, False])

    def at_t():
        return profiles(x[:21], r, trend)[1]

    m = at_t()
    assert not m[:, 2].any()
    assert m[4].tolist() == [True, True, False, False]
    assert m[5].tolist() == [False, True, False, False]
    assert m[45].tolist() == [True, False, False, False]
    assert m[9, 0] and m[8, 1]
    x[21] = 999
    np.testing.assert_array_equal(m, at_t())
    with pytest.raises(ValueError):
        profiles(x, r, trend)
    x[:20] = 0
    assert not at_t().any()


def test_same_day_weighted_controls():
    import pandas as pd
    from backtest.recall_pipeline.n13_volatility_control import paired

    n, d = paired(*(pd.DataFrame([row]) for row in ([4, 3, 1], [2, 1, 1], [2, 1, 1], [2, 0, 1])))
    assert n.iloc[0] == 3
    assert d.iloc[0] == pytest.approx(0.5)
