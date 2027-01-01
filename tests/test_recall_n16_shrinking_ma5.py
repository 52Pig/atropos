"""验证 n16_shrinking_ma5 的数值示例和入池边界。"""

import numpy as np

from recall.recall_n16_shrinking_ma5 import score


def _panel(n):
    """列为独立股票，行从信号日向历史排列，所有股票默认满足公共资格。"""
    close = np.full((70, n), 10.0)
    close[:8] = np.array([9, 9.2, 9.4, 9.6, 9.8, 10, 10.2, 10.4])[:, None]
    opening = np.full_like(close, 10.0)
    opening[1] = 10.1
    volume = np.full_like(close, 10000)
    volume[:3] = np.array([10000, 20000, 30000])[:, None]
    return dict(
        close=close,
        open=opening,
        volume=volume,
        eligible=np.ones(n, bool),
        limit_up=np.zeros_like(close, dtype=bool),
        market_cap=np.full(n, 100.0),
    )


def test_decline_and_rejections():
    """五日均价从 9.6 降至 9.4；剔除缩量不足、封板、市值不合格和缺失样本。"""
    panel = _panel(8)
    panel["volume"][1, 1] = 10000
    panel["limit_up"][4, 2] = True
    panel["market_cap"][3:5] = [490, np.nan]
    panel["eligible"][5] = False
    panel["close"][7, 6] = 9
    panel["close"][0, 7] = 9.5
    values = score(panel)
    np.testing.assert_allclose(values[0], (9.6 - 9.4) / 9.6)
    assert np.isnan(values[1:]).all()


def test_limit_window_and_open_price():
    """五天前封板不在排除窗口，日线收阳也可入池。"""
    panel = _panel(1)
    panel["limit_up"][5] = True
    panel["open"][:3] = 8
    assert np.isfinite(score(panel)[0])
