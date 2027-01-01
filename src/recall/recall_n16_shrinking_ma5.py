"""N-16 缩量与 MA5 连续走弱，观察量能收缩且平均价格下移的股票。

流通市值低于 490 亿元，今天和昨天涨幅均低于 6%，成交量连续两天减少。
近五天没有收盘涨停，五日均价连续三天下降，今天跌幅超过 1.5%。
按今天五日均价的跌幅降序排列。例如市值 100 亿元，从今天向前八天收盘
依次为 9、9.2、9.4、9.6、9.8、10、10.2、10.4 元，成交量从前天 3 万股
降至昨天 2 万股、今天 1 万股。无封板且资格合格则得分 (9.6−9.4)/9.6。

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

    # 用四个向历史方向移动的五日窗口，最后一个窗口止于 T−3，起于 T−7。
    # 连续走弱的是五日均价，个股不一定连续收阴。
    ma0, ma1, ma2, ma3 = (close[i : i + 5].mean(axis=0) for i in range(4))
    shrinking = (
        eligible
        & (cap < 490)
        & (100 * close[0] < 106 * close[1])
        & (100 * close[1] < 106 * close[2])
        & (volume[0] < volume[1])
        & (volume[1] < volume[2])
        & ~panel["limit_up"][:5].any(axis=0)  # 含今天的 5 日内不能收盘封板。
        & (1000 * ma0 < 985 * ma1)  # 最近一天跌幅严格超过 1.5%。
        & (ma1 < ma2)
        & (ma2 < ma3)
        & (ma1 > 0)
    )
    # 以 MA5 跌幅的正值排序；排除不可用的昨日均价。
    decline = np.full(cap.shape, np.nan, dtype=np.float64)
    np.divide(ma1 - ma0, ma1, out=decline, where=shrinking)
    return decline


def create_factor(params: dict, name: str):
    """通过项目统一因子入口使用冻结规则。"""
    from .daily_selection import DailySelectionFactor

    return DailySelectionFactor(name, score)
