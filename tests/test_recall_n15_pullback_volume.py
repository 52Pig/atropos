"""验证 n15_pullback_volume 的数值示例和入池边界。"""

import numpy as np

from recall.recall_n15_pullback_volume import score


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


def test_ratio_and_rejections():
    """第一只应得 1.5 分，缺市值、涨幅超限或资格不符等场景均不能入池。"""
    panel = _panel(9)
    panel["market_cap"][1:3] = [np.nan, 500]
    panel["close"][0, 3] = 10.6
    panel["close"][2, 4] = 10
    panel["close"][6, 5] = 10
    panel["volume"][0, 6] = 10000
    panel["eligible"][7] = False
    panel["open"][0, 8] = 10.4
    values = score(panel)
    assert values[0] == 1.5
    assert np.isnan(values[1:]).all()


def test_gap_up_yesterday_and_flat_candle_today():
    """昨天高开收阴但仍上涨，今天收平，均应允许。回撤锚点可来自前第七天。"""
    panel = _panel(1)
    panel["close"][2] = 9.8
    panel["close"][6:8, 0] = [10, 11]
    panel["open"][0] = panel["close"][0]
    assert score(panel)[0] == 1.5
