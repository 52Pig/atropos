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
