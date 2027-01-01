"""N-22 动量、反转、低波动、低均量四因子召回。

T 日收盘后，先在通过 70 个交易日资格检查的股票中检查流动性。最近五日
平均成交股数乘今天未复权收盘价，须达到 1,000 万元。再在合格股票中，
分别把 20 日涨幅、5 日跌幅、负的 20 日日收益波动率、负的五日均量标准化。
四项按 35%、20%、30%、15% 加权，偏好中期走强、近期回调、波动和成交量相对低的股票。
分数降序，同分按六位代码升序，每日最多 100 只，不补位。

例：只有两只合格股票，过去 20 个交易日至今天都收 10 元。最近五日每天
分别成交 100 万股和 200 万股，估算成交额分别为 1,000 万和 2,000 万元。
前三项无差异，负均量的标准分为 +1 和 −1，综合得分分别为 +0.15 和 −0.15。
"""

import numpy as np


def _standardize(values: np.ndarray) -> np.ndarray:
    """在当天流动性合格的股票间计算总体标准分，限制极端值对总分的影响。"""
    deviation = values.std(ddof=0)
    scale = 1.0 if deviation < 1e-10 else deviation
    return np.clip((values - values.mean()) / scale, -3.0, 3.0)


def score(panel: dict[str, np.ndarray]) -> np.ndarray:
    """输入为截至 T 的倒序面板，行 0 是今天。输出逐股综合分，无效或未入选为 NaN。"""
    # 跨日比较用复权价；流动性用今天原价和实际成交股数，不能再乘每手 100 股。
    close = np.asarray(panel["close"][:21], dtype=np.float64)
    volume = np.asarray(panel["volume"][:5], dtype=np.float64)
    raw = panel["raw_close"][0]
    mean_volume = volume.mean(axis=0)
    # 先剔除异常与低流动性证券，防止其改变合格股票的截面均值与标准差。
    valid = (
        panel["eligible"]
        & np.all(np.isfinite(close) & (close > 0), axis=0)
        & np.all(np.isfinite(volume) & (volume > 0), axis=0)
        & np.isfinite(raw)
        & (mean_volume * raw >= 10_000_000)
    )
    result = np.full(valid.size, np.nan)
    if not valid.any():
        return result

    prices = close[:, valid]
    # 21 个收盘价对应截至今天的 20 个单日收益，计算总体标准差，不使用次日价格。
    daily_returns = prices[:-1] / prices[1:] - 1.0
    momentum = prices[0] / prices[20] - 1.0
    reversal = 1.0 - prices[0] / prices[5]
    low_volatility = -daily_returns.std(axis=0, ddof=0)
    # 低量只在已满足成交额门槛的截面内加分，不能抵消准入过滤。
    result[valid] = (
        0.35 * _standardize(momentum)
        + 0.20 * _standardize(reversal)
        + 0.30 * _standardize(low_volatility)
        + 0.15 * _standardize(-mean_volume[valid])
    )
    return result


def create_factor(params, name):
    """按冻结的 N-22 规则注册独立日频召回通路。"""
    from .daily_selection import DailySelectionFactor

    return DailySelectionFactor(name, score)
