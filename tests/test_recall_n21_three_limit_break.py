"""N-21 的合成日线案例，不读取真实行情和评价标签。"""

import numpy as np

from recall.recall_n21_three_limit_break import score


def _panel(*days):
    """每列从 10 元开始，连续 3 个涨停后平收 j 天。"""
    close = np.full((70, len(days)), 10.0)
    upper = np.zeros_like(close, dtype=bool)
    for column, j in enumerate(days):
        upper[j : j + 3, column] = True
        for i in range(3):
            close[: j + 3 - i, column] = round(10 * 1.1 ** (i + 1), 2)
    return dict(
        close=close, raw_close=close.copy(), limit_up=upper, eligible=np.ones(len(days), dtype=bool)
    )


def test_example_and_time_bounds():
    """复核文件头示例，同时检查最短、最长观察天数和范围外样本。"""
    panel = _panel(1, 7, 0, 8)
    panel["close"][0, 0] = 13.31
    panel["raw_close"][0, 0] = panel["close"][0, 0]
    np.testing.assert_equal(score(panel), [1 / 1, 1 / 7, np.nan, np.nan])


def test_require_exact_streak_and_quiet_neighbors():
    """连板前一天、断板中途和今天均不能涨到 6%。缺板、多板或无资格也拒绝。"""
    panel = _panel(*([3] * 7))
    panel["close"][3 + 3, 0] = 10.6
    panel["close"][1, 1] = panel["close"][2, 1] * 1.07
    panel["close"][0, 2] = panel["close"][1, 2] * 1.07
    panel["limit_up"][3 + 3 - 1, 3] = False
    panel["limit_up"][3 + 3, 4] = True
    panel["eligible"][5] = False
    panel["limit_up"][:, 6] = False
    assert np.isnan(score(panel)).all()


def test_immediate_predecessor_only():
    """连板前第二日的涨幅不构成排除条件，避免旧代码错位一天。"""
    panel = _panel(3)
    panel["close"][3 + 3 + 1, 0] = 10.7
    assert score(panel)[0] == 1 / 3


def test_price_in_fen():
    """39.99 元可入，40 元即使存在微小还原误差也不能入选。"""
    panel = _panel(2, 2, 2)
    panel["raw_close"][0] = [39.99, 39.99999999, 40.01]
    np.testing.assert_equal(score(panel), [0.5, np.nan, np.nan])
