import numpy as np
import pytest

from src.backtest.recall_pipeline.n13_path_replay import generate


@pytest.mark.parametrize("cut", [60, 127])
def test_replay_cannot_see_future_or_use_label_validity(cut):
    if cut >= 127:
        pytest.importorskip("lightgbm")
    rng = np.random.default_rng(5510)
    n, size = cut + 3, 530
    data = rng.uniform(1, 2, size=(n + 61, size, 8))
    data[:, :, 6] = 1
    blocked = np.zeros((n, size), bool)
    blocked[:, :10] = True
    z = dict(
        data=data,
        days=np.arange(n),
        status=np.ones((n, size), bool),
        symbols=np.arange(size).astype(str),
    )
    ref = generate(z, blocked, "test")
    assert (ref >= 10).all()
    assert (np.diff(np.sort(ref, axis=-1), axis=-1) > 0).all()
    data[61 + cut :] = 42
    blocked[cut:] = True
    z["status"][cut:] = False
    # Keep later days executable but change the universe and flip all future bars.
    blocked[cut:, 20:] = False
    z["status"][cut:, 20:] = True
    z["label"] = rng.integers(-1, 2, (n, size))
    np.testing.assert_equal(ref[:cut], generate(z, blocked, "tampered")[:cut])
