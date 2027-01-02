"""八路共用的日期边界、状态与限价验证。"""

from pathlib import Path
import numpy as np
from backtest.recall_pipeline.daily_routes import session
from backtest.recall_pipeline.factors import build_factors


def sample():
    bars = np.tile([10.0, 10.0, 10.0, 10.0, 2e6, 2e7, 1.0, 10.0], (71, 3, 1))
    return (
        None,
        0,
        ["000001", "000002", "000003"],
        bars,
        np.ones((71, 3), bool),
        np.full((71, 3), 100.0),
        {},
    )


def test_future_mutation():
    """截断和篡改未来一天的量价、状态、市值，今天八路的评分和入选顺序都不变。"""
    data = sample()
    short = (*data[:3], *(a[:70] for a in data[3:6]), {})
    first = session(short, 69)
    data[3][70] = 1e9
    data[4][70] = False
    data[5][70] = 0
    second = session(data, 69)
    for k in first:
        np.testing.assert_equal(first[k], second[k])
    root = Path(__file__).resolve().parents[1]
    for i in range(15, 23):
        script = next((root / "src/recall").glob(f"recall_n{i}_*.py")).stem
        (factor,) = build_factors([dict(script=script, name=script[7:])])
        assert list(factor.select(first).items()) == list(factor.select(second).items())


def test_limit_tick_and_holes():
    """10.05 元的主板涨停四舍五入到 11.06 元，窗口中缺失或非正常状态须排除。"""
    data = sample()
    data[3][69, 0, [1, 3, 7]] = 11.06, 11.06, 10.05
    data[3][10, 1] = np.nan
    data[4][2, 2] = False
    panel = session(data, 69)
    assert panel["limit_up"][0, 0]
    assert panel["eligible"].tolist() == [True, False, False]


def test_n27_reversal_and_future_isolation():
    """制造一个市场以外的个股急跌，只有当日重新转强才入选。"""
    from recall.recall_n27_residual_reversal import create_factor

    rng = np.random.default_rng(27)
    symbols = [f"{i:06d}" for i in range(1, 42)]
    returns = rng.normal(0, 0.006, (71, 1)) + rng.normal(0, 0.004, (71, len(symbols)))
    returns[64:69, 0] = -0.03
    returns[69, 0] = 0.025
    c = 10 * (1 + returns).cumprod(axis=0)
    prev = np.vstack([np.full_like(c[0], 10), c[:-1]])
    vol = np.ones_like(c) * 1000
    bars = np.stack([c, c, c, c, vol, vol * c, np.ones_like(c), prev], axis=2)
    normal = np.ones_like(c, dtype=bool)
    data = (None, 0, symbols, bars, normal, c.copy(), {})
    factor = create_factor({}, "n27_residual_reversal")
    picks = factor.select(session(data, 69))
    assert symbols[0] in picks and all(0 < v <= 1 for v in picks.values())
    bars[70] = np.nan
    normal[70] = False
    assert list(factor.select(session(data, 69)).items()) == list(picks.items())
    normal[60, 0] = False
    assert symbols[0] not in factor.select(session(data, 69))
    normal[60, 0] = True
    bars[69, 0, :4] = c[68, 0] * 0.99
    assert symbols[0] not in factor.select(session(data, 69))
    bars[42, 0] = np.nan
    assert not session(data, 69)["eligible"][0]
    bars[:70] = [10, 10, 10, 10, 100, 1000, 1, 10]
    assert not factor.select(session(data, 69))


def test_n27_quiet_pullback_limit_and_future():
    """两份相同历史，未来量价与状态被污染也不能改变今日十只名单。"""
    from recall.recall_n27_residual_reversal import create_factor

    rng = np.random.default_rng(2702)
    r = rng.normal(0, 0.01, (71, 100))
    r[64:69, :40] -= 0.03
    c = 10 * (1 + r).cumprod(axis=0)
    prev = np.vstack([np.full_like(c[0], 10), c[:-1]])
    vol = np.ones_like(c) * 1000
    bars = np.stack([c, c, c, c, vol, vol * c, np.ones_like(c), prev], axis=2)
    data = (None, 0, [f"{i:06d}" for i in range(100)], bars, c > 0, c.copy(), {})
    factor = create_factor({"top_k": 150, "selection_limit": 10}, "n27_residual_reversal")
    picks = factor.select(session(data, 69))
    assert len(picks) == 10 and factor.top_k == 150
    bars[70] = np.nan
    data[4][70] = False
    assert list(factor.select(session(data, 69)).items()) == list(picks.items())
    first = next(iter(picks))
    bars[69, int(first), 5] *= 100
    assert first not in factor.select(session(data, 69))


def test_n27_sustained_pullback_windows_and_future():
    """用日期正序的原始数据手算五日缩量与日内波动，篡改次日后名单不变。"""
    from recall.recall_n27_residual_reversal import create_factor

    rng = np.random.default_rng(2703)
    r = rng.normal(0, 0.01, (71, 100))
    r[64:69, :40] -= 0.03
    c = 10 * (1 + r).cumprod(axis=0)
    o = np.vstack([np.full_like(c[0], 10), c[:-1]])
    vol = rng.uniform(500, 1500, c.shape)
    amount = vol * c
    bars = np.stack(
        [o, np.maximum(c, o), np.minimum(c, o), c, vol, amount, np.ones_like(c), o], axis=2
    )
    data = (None, 0, [f"{i:06d}" for i in range(100)], bars, c > 0, c.copy(), {})
    factor = create_factor(
        {"top_k": 150, "selection_limit": 10, "sustained": True}, "n27_residual_reversal"
    )
    picks = factor.select(session(data, 69))
    assert len(picks) == 10
    for symbol, value in picks.items():
        j = int(symbol)
        ratio = amount[65:70, j].mean() / amount[45:65, j].mean()
        expected = np.sqrt(c[64, j] / c[9, j]) * np.std(c[9:69, j] / o[9:69, j] - 1) / (1 + ratio)
        np.testing.assert_allclose(value, expected)
    bars[70] = np.nan
    data[4][70] = False
    data[5][70] = 0
    assert list(factor.select(session(data, 69)).items()) == list(picks.items())
