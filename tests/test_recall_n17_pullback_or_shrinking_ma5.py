"""验证 n17_pullback_or_shrinking_ma5 的数值示例和入池边界。"""

import numpy as np

from recall.recall_n17_pullback_or_shrinking_ma5 import score


def _panel(n):
    """列为独立股票，行从信号日向历史排列，所有股票默认满足公共资格。"""
    close = np.full((70, n), 10.0)
    close[:8] = np.array([10.3, 10, 10.2, 10, 10, 10, 11, 10])[:, None]
    opening = np.full_like(close, 10.0)
    opening[1] = 10.1
    volume = np.full_like(close, 10000)
    volume[0] = 15000
    return dict(
        close=close,
        open=opening,
        volume=volume,
        eligible=np.ones(n, bool),
        limit_up=np.zeros_like(close, dtype=bool),
        market_cap=np.full(n, 100.0),
    )


def test_two_pools_are_ranked_independently():
    """第一类两只按放量程度得 1、0.5 分，第二类唯一一只得 1 分。"""
    panel = _panel(4)
    panel["volume"][0, 0] = 20000
    panel["volume"][:3, 2] = [10000, 20000, 30000]
    panel["close"][:8, 2] = [9, 9.2, 9.4, 9.6, 9.8, 10, 10.2, 10.4]
    panel["market_cap"][3] = np.nan
    np.testing.assert_allclose(score(panel), [1, 0.5, 1, np.nan])


def test_rank_before_truncation():
    """101 只并列时按代码排名；即使最后一名也应在最终截断之前获得分数。"""
    panel = _panel(101)
    panel["symbols"] = [f"{i:06d}" for i in range(101, 0, -1)]
    np.testing.assert_allclose(score(panel), np.arange(1, 102) / 101)
    panel["eligible"][:] = False
    assert np.isnan(score(panel)).all()
