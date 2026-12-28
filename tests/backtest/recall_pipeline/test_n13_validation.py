import numpy as np
import pandas as pd
from backtest.recall_pipeline.n13_validation import signals


def test_future_mutation_and_truncation():
    price = np.array([100, 110] * 25, dtype=float)
    b = pd.DataFrame(
        dict(close=price, adj_factor=1.0, high=price + 3, low=price - 3, prev_close=100, volume=10)
    )
    old = signals(b.iloc[:31])
    assert old.loc[30, ["g26", "g27", "g39"]].all()
    pd.testing.assert_frame_equal(old, signals(b).loc[:30])
    b.loc[31:, :] = 0
    pd.testing.assert_frame_equal(old, signals(b).loc[:30])
    b.loc[12, "volume"] = 0
    assert 30 not in signals(b).index
    b.loc[12, :] = np.nan
    assert 30 not in signals(b).index


def test_adjustment_and_warmup():
    b = pd.DataFrame(
        dict(
            close=[100.0] * 15 + [50.0] * 10,
            adj_factor=[1.0] * 15 + [2.0] * 10,
            volume=1,
            high=100,
            low=95,
            prev_close=100,
        )
    )
    out = signals(b)
    assert out.index.min() == 20
    assert not out[["g26", "g27", "g39"]].any().any()


def test_profile_windows_and_masks():
    from backtest.recall_pipeline.n13_profiles import profiles
    import pytest

    b = np.ones((22, 2, 8))
    b[:, :, 3] = np.array([100, 110] * 11)[:, None]
    b[:, :, 1] = 103
    b[:, :, 2] = 99
    b[:, :, 7] = 100
    status = np.array([True, False])
    names, before = profiles(b[:21], status)
    assert len(names) == 46 and before[0, 0] and not before[:, 1].any()
    b[-1, :, :] = np.nan
    np.testing.assert_array_equal(before, profiles(b[:21], status)[1])
    with pytest.raises(ValueError):
        profiles(b, status)
    b[8, 0, 4] = 0
    assert not profiles(b[:21], status)[1].any()


def test_activation_pit_and_partitions():
    from backtest.recall_pipeline.n13_activation import activation
    import pytest

    rng = np.random.default_rng(13)
    b = np.ones((70, 100, 8))
    b[:, :, 3] = np.cumprod(1 + rng.normal(0.003, 0.025, (70, 100)), axis=0)
    b[:, :, 1] = b[:, :, 3] * 1.02
    b[:, :, 2] = b[:, :, 3] * 0.97
    b[:, :, 5] = rng.uniform(1e7, 2e8, (70, 100))
    valid = np.ones(100, dtype=bool)
    valid[-1] = False
    masks, ok = activation(b[:62], valid)
    assert not ok[-1] and not masks[:, -1].any()
    assert masks[30].any()
    for parent, left, right in [
        (31, 45, 46),
        (31, 43, 47),
        (31, 48, 63),
        (63, 49, 50),
        (63, 55, 56),
    ]:
        np.testing.assert_array_equal(masks[parent - 1], masks[left - 1] | masks[right - 1])
        assert not (masks[left - 1] & masks[right - 1]).any()
    b[62:] = np.nan
    np.testing.assert_array_equal(activation(b[:62], valid)[0], masks)
    with pytest.raises(ValueError):
        activation(b, valid)
    b[0, 0, 4] = 0
    assert not activation(b[:62], valid)[1][0]
