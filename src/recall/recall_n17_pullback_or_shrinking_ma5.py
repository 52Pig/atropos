"""N-17 回撤放量或缩量走弱，独立从历史行情找两类股票，保留任一信号。

第一类为市值低于 500 亿元、昨天收阴且涨跌幅非零、回撤超过 5%，今天
收阳或收平、涨跌幅在 [−0.56%, 6%) 的放量股，按今日与昨日量比降序。
第二类为市值低于 490 亿元、近两日涨幅均低于 6%、连续两天缩量、五日
未封板、五日均价连续三天下降且今天跌幅超过 1.5% 的股票，按该跌幅降序。
每类按完整名单换算名次分，取两类中较大者，先去重再截断。
例如今天甲、乙的成交量分别从昨天 1 万股增至 2 万股、1.5 万股，均满足
第一类且无其他入选者，则甲得 1 分、乙得 0.5 分。第二类唯一入选者也得 1 分。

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

    # 每列只对应一只股票。两类原始分数单位不同，转换成各自池内的名次分。
    result = np.zeros(cap.shape, dtype=np.float64)
    symbols = panel.get("symbols")
    for values in (expansion, decline):
        selected = np.flatnonzero(np.isfinite(values))
        size = len(selected)
        if not size:
            continue
        # 默认行情列按代码升序；显式传入代码时也支持乱序输入。
        codes = selected if symbols is None else np.asarray(symbols)[selected]
        order = selected[np.lexsort((codes, -values[selected]))]
        # 完整池长 m，第一名 1，末名 1/m。此处不能提前裁成 100 只。
        ranks = np.arange(size, 0, -1) / size
        result[order] = np.maximum(result[order], ranks)
    return np.where(result > 0, result, np.nan)


def create_factor(params: dict, name: str):
    """通过项目统一因子入口使用冻结规则。"""
    from .daily_selection import DailySelectionFactor

    return DailySelectionFactor(name, score)
