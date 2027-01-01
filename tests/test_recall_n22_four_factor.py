"""N-22 的截面过滤、排序方向、权重和极值处理。"""

import numpy as np

from recall.recall_n22_four_factor import create_factor, score


def _panel(size):
    """价格为 10 元，成交股数恰好满足最低估算成交额。"""
    return {
        "eligible": np.ones(size, dtype=bool),
        "close": np.full((70, size), 10.0),
        "raw_close": np.full((70, size), 10.0),
        "volume": np.full((70, size), 1_000_000.0),
    }


def test_four_factor_example_and_exclusion_before_standardization():
    """复核文件头低量加分示例，剔除股票不得污染标准化截面。"""
    data = _panel(5)
    data["volume"][:, 1] *= 2
    data["raw_close"][0, 2] = 9.99
    data["eligible"][3] = False
    data["close"][20, 4] = np.nan
    data["close"][0, 2:] = 100
    np.testing.assert_allclose(score(data), [0.15, -0.15, np.nan, np.nan, np.nan])


def test_four_factor_windows_and_signs():
    """第一只较二十日前上涨、较五日前下跌且波动更大，等量时得分为 0.35+0.20−0.30。"""
    data = _panel(2)
    data["close"][20, 0] = 9.0
    data["close"][5, 0] = 11.0
    data["close"][21:, 1] = 1000.0
    data["volume"][5:, 1] = 100_000_000
    np.testing.assert_allclose(score(data), [0.25, -0.25])


def test_four_factor_outlier_and_empty_pool():
    """极端大成交量的标准分限于负三；单只合格得零分，空池不补。"""
    data = _panel(12)
    data["volume"][:, 0] = 100_000_000
    np.testing.assert_allclose(score(data)[0], -0.45)
    data["eligible"][1:] = False
    assert score(data)[0] == 0
    data["eligible"][0] = False
    assert np.isnan(score(data)).all()


def test_factory_respects_daily_limit_and_ties():
    """默认每日最多取一百只，同分按证券代码升序。"""
    data = _panel(102)
    data["symbols"] = [f"{n:06d}" for n in range(102, 0, -1)]
    selected = create_factor({}, "n22_four_factor").select(data)
    assert list(selected) == sorted(data["symbols"])[:100]
