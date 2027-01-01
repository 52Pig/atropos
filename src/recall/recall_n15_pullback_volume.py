"""N-15 回撤放量收阳，寻找回撤后出现量价修复的股票。

流通市值低于 500 亿元，昨天收阴且涨跌幅非零，相对前第 6、7 日收盘价的
较高值回撤超过 5%。今天收阳或收平，涨跌幅在 [−0.56%, 6%) 且放量。
按今天成交量除以昨天成交量降序排列。例如前第 6、7 日收盘 11、10 元，
前天收 10.2 元，昨天开 10.1 收 10 元，今天开 10 收 10.3 元。
若市值 100 亿元、成交量从 1 万股增至 1.5 万股，其他资格合格则得 1.5 分。

仅使用截至 T 日收盘的同基准复权价、成交股数和当日已生效市值（亿元）。
最终按分数降序，同分按六位证券代码升序，最多 100 只，不补位。
"""

import numpy as np


def score(panel: dict) -> np.ndarray:
    """按列返回每只股票的原始分数，未入选为 NaN。第 0 行是 T，后续行逐日向过去。"""
    close = panel["close"]
    volume = panel["volume"]
    cap = panel["market_cap"]
    # 公共资格要求连续 70 个交易日有效。市值缺失不能按小市值处理。
    eligible = panel["eligible"] & np.isfinite(cap) & (cap > 0)

    # 只用前第 6、7 个交易日的较高收盘价，不用窗口最高价。
    opening = panel["open"]
    anchor = np.maximum(close[6], close[7])
    pullback = (
        eligible
        & (cap < 500)
        & (close[1] < opening[1])
        & (close[1] != close[2])  # 昨日收阴，较前日涨跌幅非零，允许高开收阴。
        & (100 * close[1] < 95 * anchor)
        & (close[0] >= opening[0])
        & (10000 * close[0] >= 9944 * close[1])  # 今日收益下限为 −0.56%，包含等号。
        & (100 * close[0] < 106 * close[1])
        & (volume[0] > volume[1])
        & (volume[1] > 0)
    )
    # 只给通过筛选的证券打分，避免停牌或缺量导致除零。
    expansion = np.full(cap.shape, np.nan, dtype=np.float64)
    np.divide(volume[0], volume[1], out=expansion, where=pullback)
    return expansion


def create_factor(params: dict, name: str):
    """通过项目统一因子入口使用冻结规则。"""
    from .daily_selection import DailySelectionFactor

    return DailySelectionFactor(name, score)
