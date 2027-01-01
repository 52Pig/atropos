"""N-20 二连板断板观察

寻找恰好出现二连板、随后涨势放缓的沪深主板股票。仅用 T 日收盘及以前的数据。
数最后一次封板后经过的交易日数 j，含今天，允许 2 到 20 天。今日未复权收盘价须低于 40 元。
连板开始的前一天和断板后每一天都必须没封板，且各自涨幅严格低于 6%。

按交易日从早到晚举例（此前行情正常且有连续 70 个有效交易日）：
T−4 平收 → T−3 涨停 → T−2 涨停 → 昨天平收 → 今天平收。
T−4 收 10 元，两次涨停至 12.10 元，昨天和今天均收 12.10 元，得 0.5 分。
断板越近，1/j 越大。流水线按分数降序、同分按六位代码升序，最多取 100 只，不补足。
"""

import numpy as np


def score(panel: dict[str, np.ndarray]) -> np.ndarray:
    """每列为一只股票，行 0 为今天，行 1 为昨天。返回每只股票的分数，未入选为 NaN。"""
    # 为判断连板前一天的涨幅，还需要其前一天的复权收盘价。
    close = panel["close"][:24]
    # 涨停标志由数据适配层按各日的未复权参考价和价格档位判定。
    upper = panel["limit_up"][:23]
    # 从今天往过去找最近的封板。全为 False 时 argmax 也返回 0，和今天
    # 仍然封板一样不符合断板条件。更早的封板必然无法通过断板期间的检查。
    days = upper[:21].argmax(axis=0)
    valid = panel["eligible"] & (days >= 2)

    # 原收盘先按分还原，避免复权换算误差让正好 40 元的股票误入。
    price = np.rint(panel["raw_close"][0] * 100)
    valid &= (price > 0) & (price < 4000)

    # 用同基准复权收盘价判断 6% 门槛，不把除权造成的价差当成涨跌。
    with np.errstate(divide="ignore", invalid="ignore"):
        quiet = ~upper & (close[:-1] / close[1:] < 1.06)

    columns = np.arange(days.size)
    # 断板至今天的每一天都要合格。索引 0 处对应的无效 j 已被排除。
    valid &= np.logical_and.accumulate(quiet[:20], axis=0)[np.maximum(days - 1, 0), columns]
    # 必须恰好 2 次封板，紧邻连板开始的前一交易日也要检查，不能跳过。
    for offset in range(2):
        valid &= upper[days + offset, columns]
    valid &= quiet[days + 2, columns]

    scores = np.full(days.size, np.nan)
    scores[valid] = 1.0 / days[valid]
    return scores


def create_factor(params, name):
    """用已登记的固定规则创建独立通路。"""
    from .daily_selection import DailySelectionFactor

    return DailySelectionFactor(name, score)
