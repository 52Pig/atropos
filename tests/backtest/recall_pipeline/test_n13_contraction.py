import numpy as np
import pytest
from backtest.recall_pipeline.n13_contraction import structures
from backtest.recall_pipeline.n13_relative_path import paths, ranks


def test_history_and_cutoff():
    b = np.ones((63, 230, 8))
    rv = np.full((22, 230), 0.04)
    rv[20] = 0.03
    ok = np.ones(230, bool)

    def compute():
        return structures(b[:62], rv[:21], ok, ok)[1], paths(b[:62], ok, ok)[1]

    w, x = compute()
    assert w.shape == (33, 230)
    assert x.shape == (93, 230)
    assert w[1].all() and not w[2].any()
    assert x[1].sum() == 50 and x[1, :50].all()
    assert x[2].sum() == 100 and x[3].sum() == 200
    b[-1] = 500
    rv[-1] = 100
    for a, z in zip(compute(), (w, x)):
        np.testing.assert_array_equal(a, z)
    with pytest.raises(ValueError):
        paths(b, ok, ok)
    with pytest.raises(ValueError):
        structures(b[:62], rv, ok, ok)
    np.testing.assert_allclose(
        ranks(np.array([2, 2, 100, 1]), np.array([True, True, False, True])),
        [2 / 3, 2 / 3, 0, 1 / 6],
    )


def test_breadth_threshold_and_same_day_ties():
    from backtest.recall_pipeline.n13_breadth import breadth

    ok = np.ones(400, bool)
    board = np.arange(400) < 200
    bars = np.ones((63, 400, 8))
    bars[-2, :300, 3] = 1.01
    names, masks = breadth(bars[:-1], ok, board, ~board)
    j = names.index("双创100排除普涨")
    assert masks[j].sum() == 100
    assert masks[25, :100].all()
    bars[-1] = 99
    np.testing.assert_array_equal(masks, breadth(bars[:-1], ok, board, ~board)[1])
    bars[-2, 300, 3] = 1.01
    assert not breadth(bars[:-1], ok, board, ~board)[1][j].any()


def test_recovery_and_scale_inputs():
    from backtest.recall_pipeline.n13_market_activity import recovery
    from backtest.recall_pipeline.n13_scale import scale

    signals = np.ones((62, 7))
    signals[41:61, 1] = 0.5
    signals[56:61, 5] = 0.5
    assert not recovery(signals[:61])[1][5]
    signals[61] = 500
    assert not recovery(signals[:61])[1][5]
    signals[56:61, 5] = 1
    assert recovery(signals[:61])[1][5]
    with pytest.raises(ValueError):
        recovery(signals)
    bars = np.ones((42, 600, 8))
    board = np.arange(600) < 300

    def at_t():
        return scale(bars[:41], np.ones(600, bool), board, ~board)[1]

    masks = at_t()
    assert masks[0].sum() == 100
    assert masks[-2].sum() == 500
    assert not masks[0, 300:].any()
    bars[41] = 1000
    np.testing.assert_array_equal(masks, at_t())
