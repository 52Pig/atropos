"""N-18 七日内均线新转多。

T 日收盘后，在通过 70 个交易日资格检查的沪深主板股票中，寻找刚转强且没有急涨的股票。
今天的未复权收盘价须低于 40 元。用同一基准的复权收盘价计算均线和涨幅。
从今天到前六个交易日逐日回看，找出 MA5 > MA10 > MA20 > MA30 首次成立、
且之前一天未成立的事件。若事件距今 i 个交易日，最近 max(3, i+2) 天每天涨幅
都须小于 6%。今天不要求仍保持多头排列。

例：过去每天都收 10 元，今天收 10.50 元，四条均线首次严格依次递减，
今天上涨 5%，之前两天持平，得分 1。若同一转多事件发生在昨天，今天持平，
得分为 1/2。按最近合格事件的 1/(1+i) 降序，同分按六位代码升序，最多 150 只。
"""

import numpy as np


def score(panel: dict[str, np.ndarray]) -> np.ndarray:
    """输入为截至 T 的倒序面板，第 0 行为今天。返回各股分数，未入选为 NaN。"""
    # 最远事件在 T-6，需要用 T-7 的 30 日线判断是否刚转多，最早用到 T-36。
    close = np.asarray(panel["close"][:37], dtype=np.float64)
    raw = panel["raw_close"][0]
    valid = panel["eligible"] & (raw > 0) & (raw < 40)
    valid = valid & np.all(np.isfinite(close) & (close > 0), axis=0)
    result = np.full(valid.size, np.nan)
    if not valid.any():
        return result

    prices = close[:, valid]
    # 所有窗口先减同一个基准价，不改变均线间的大小关系，避免恒价因累加误差转多。
    sums = np.cumsum(prices - prices[0], axis=0)
    sums = np.vstack((np.zeros_like(prices[0]), sums))

    def moving_average(days: int) -> np.ndarray:
        """一次计算 T、T-1、…、T-7 的均线，每个窗口都含对应当天。"""
        return (sums[days : days + 8] - sums[:8]) / days

    ma5, ma10, ma20, ma30 = (moving_average(days) for days in (5, 10, 20, 30))
    bullish = (ma5 > ma10) & (ma10 > ma20) & (ma20 > ma30)
    new_event = bullish[:7] & ~bullish[1:8]

    # 倒序相邻收盘价比值必须小于 1.06。累计检查覆盖事件前一天起至今天，至少三天。
    mild = np.logical_and.accumulate(prices[:8] / prices[1:9] < 1.06, axis=0)
    qualified = new_event & mild[np.maximum(3, np.arange(7) + 2) - 1]
    # argmax 对全 False 也会返回 0，须单独屏蔽无事件的股票。
    result[valid] = np.where(qualified.any(axis=0), 1.0 / (1 + qualified.argmax(axis=0)), np.nan)
    return result


def create_factor(params, name):
    """按冻结的 N-18 规则注册独立日频召回通路。"""
    from .daily_selection import DailySelectionFactor

    return DailySelectionFactor(name, score, params.get("top_k", 150))
