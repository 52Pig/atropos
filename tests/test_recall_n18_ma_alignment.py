"""N-18 的交易日边界、价格基准和新转多判定。"""

import numpy as np

from recall.recall_n18_ma_alignment import create_factor, score


def _panel(size):
    """所有股票此前平盘，测试中只改变指定交易日。"""
    return {
        "eligible": np.ones(size, dtype=bool),
        "close": np.full((70, size), 10.0),
        "raw_close": np.full((70, size), 10.0),
    }


def test_alignment_example_and_seven_session_boundary():
    """复核文件头的今天、昨天示例，前六日仍可入选，前七日已超出窗口。"""
    data = _panel(5)
    for column, offset in enumerate((0, 1, 6, 7)):
        data["close"][: offset + 1, column] = 10.50
    data["raw_close"][:] = data["close"]
    np.testing.assert_allclose(score(data), [1.0, 0.5, 1 / 7, np.nan, np.nan])


def test_alignment_recent_return_filter_and_raw_price_cap():
    """今天恰好上涨 6%、原价 40 元、失去资格或缺历史日时拒绝，复权价高不影响原价上限。"""
    data = _panel(5)
    data["close"][0] = 10.50
    data["close"][0, 0] = 10.60
    data["raw_close"][0, 1] = 40
    data["eligible"][2] = False
    data["close"][35, 3] = np.nan
    data["close"][:, 4] *= 10
    np.testing.assert_allclose(score(data), [np.nan, np.nan, np.nan, np.nan, 1.0])


def test_alignment_event_need_not_persist_and_return_window_extends_to_pre_event():
    """转多后即使跌回均线下方也保留信号。前六日转多需检查最近八次涨幅。"""
    data = _panel(3)
    data["close"][:7] = 10.59
    data["close"][0, 0] = 7
    data["close"][8, 1] = 9.42
    data["close"][9, 2] = 9.42
    np.testing.assert_allclose(score(data), [1 / 7, np.nan, 1 / 7])


def test_factory_respects_daily_limit_and_ties():
    """同分时按代码升序，单路不超过 150 只。"""
    data = _panel(152)
    data["close"][0] = 10.5
    data["raw_close"][0] = 10.5
    data["symbols"] = [f"{n:06d}" for n in range(152, 0, -1)]
    selected = create_factor({}, "n18_ma_alignment").select(data)
    assert list(selected) == sorted(data["symbols"])[:150]
