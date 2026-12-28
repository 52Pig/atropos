import numpy as np
import pytest
from backtest.recall_pipeline.n13_market_shocks import shocks


def test_shock_uses_completed_session_not_next_bar():
    b = np.ones((63, 201, 8))
    b[61, :120, 3] = 0.75
    b[61, 120:130, 3] = 0.84
    ok = np.ones(201, bool)
    ok[0] = False
    names, m, state = shocks(b[:62], ok)
    assert names[32] == "市场回撤至少20%·回撤15%"
    assert m[32].sum() == 129
    assert m[34].sum() == 100
    assert m[34, 1:101].all()
    assert not m[:, 0].any()
    b[-1] *= 100
    np.testing.assert_array_equal(shocks(b[:62], ok)[1], m)
    with pytest.raises(ValueError):
        shocks(b, ok)
    b[61, :120, 3] = 1
    assert not shocks(b[:62], ok)[1][32].any()


def test_confirmation_cutoff_empty_and_ties():
    from backtest.recall_pipeline.n13_rebound import rebound
    from backtest.recall_pipeline.n13_breadth_turn import turns

    b = np.ones((63, 121, 8))
    s = np.zeros((12, 8))
    s[0, 5] = 0.2
    s[10, [0, 4, 6, 7]] = [0.04, -0.21, 0.95, 1.5]
    ok = np.ones(121, bool)
    ok[0] = False
    patterns, m = rebound(b[:62], ok, s[5:11])
    assert patterns[16] == "深跌且放量深回撤100"
    assert m[16].sum() == 100 and m[16, 1:101].all()
    assert turns(s[:11])["恐慌后强反转"]
    assert not turns(s[1:11])["恐慌后强反转"]
    b[-1] *= 100
    s[-1] = 1
    np.testing.assert_array_equal(m, rebound(b[:62], ok, s[5:11])[1])
    assert not rebound(b[:62], ~np.ones_like(ok), s[5:11])[1].any()
    with pytest.raises(ValueError):
        turns(s)
    with pytest.raises(ValueError):
        rebound(b, ok, s[5:11])
