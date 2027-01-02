"""N-27 v0.3 持续缩量 / v0.2 缩量回撤 / v0.1 异常下跌后修复的五维评分。第 0 行为信号日，向下为过去。"""

import numpy as np
import pandas as pd

from .daily_selection import DailySelectionFactor


def _residuals(returns):
    """仅用 T-65 至 T-6 拟合正常市场暴露，返回最近六天的标准化异常收益。"""
    market = returns.mean(axis=1, keepdims=True)
    x = market[6:] - market[6:].mean()
    variance = np.mean(x**2)
    if variance <= 1e-12:
        return None
    center = returns[6:].mean(axis=0)
    beta = (x * (returns[6:] - center)).mean(axis=0) / variance
    errors = returns - center - beta * (market - market[6:].mean())
    sigma = np.sqrt(np.mean(errors[6:] ** 2, axis=0))
    return errors[:6] / np.where(sigma > 1e-6, sigma, np.nan)


def score(panel):
    """完整主板截面评分。先比较特征，再用超跌和修复事件筛选，避免在小池内排名。"""
    result = np.full(len(panel["symbols"]), np.nan)
    ids = np.flatnonzero(panel["eligible"])
    if ids.size < 30:
        return result
    close = panel["close"][:, ids]
    returns = close[:66] / close[1:67] - 1
    residual = _residuals(returns)
    if residual is None:
        return result
    valid = np.isfinite(residual).all(axis=0)
    valid &= ~(panel["limit_up"][0, ids] | panel["limit_down"][0, ids])
    ids = ids[valid]
    if not ids.size:
        return result
    e = residual[:, valid]
    r = returns[:, valid]
    z = -e[1:].sum(axis=0) / np.sqrt(5)
    event = (z >= 1) & (e[0] > 0) & (e[0] > e[1]) & (r[0] > 0)
    if not event.any():
        return result

    c, h, low, amount = (panel[k][:61, ids] for k in ("close", "high", "low", "amount"))
    history = slice(1, 21)
    total = amount[history].sum(axis=0)

    def width(days):
        return h[1 : days + 1].max(axis=0) / low[1 : days + 1].min(axis=0) - 1

    def points(*values):
        return pd.DataFrame(values).rank(axis=1, pct=True).to_numpy().mean(axis=0)

    # 历史弹性与当前成交支撑。支撑只统计今天以前覆盖现价的交易日。
    elasticity = points(width(20), width(60), r[history].std(axis=0))
    covered = (low[history] <= c[0]) & (c[0] <= h[history])
    support = points(
        (covered * amount[history]).sum(axis=0) / total,
        -np.abs(c[0] / c[history].mean(axis=0) - 1),
        -np.abs(c[0] / low[1:6].min(axis=0) - 1),
    )

    def change(sign):
        """近三天减此前三天。上涨看增强，下跌看减弱，分母始终使用三天。"""
        mask = sign * r[:6] > 0
        squares = mask * r[:6] ** 2
        cash = mask * amount[:6]
        vol = np.sqrt(squares[:3].mean(axis=0)) - np.sqrt(squares[3:].mean(axis=0))
        flow = (cash[:3].sum(axis=0) - cash[3:].sum(axis=0)) / total
        return sign * vol, sign * flow

    fading = points(*change(-1))
    recovery = points(*change(1), e[0] - e[1])
    combined = (
        0.15 * elasticity + 0.25 * points(z) + 0.15 * support + 0.20 * fading + 0.25 * recovery
    )
    result[ids[event]] = combined[event]
    return result


def quiet_pullback(panel, *, sustained=False):
    """只使用当时可见的量价。跌幅按市场暴露衡量，不再等待当天收阳。"""
    result = np.full(len(panel["symbols"]), np.nan)
    ids = np.flatnonzero(panel["eligible"])
    if ids.size < 30:
        return result
    c = panel["close"][:, ids]
    r = c[:66] / c[1:67] - 1
    e = _residuals(r)
    if e is None:
        return result
    # 此前五天累计表现弱于市场模型。两个版本的成交额基准均排除观察窗口。
    valid = e[1:].sum(axis=0) < 0
    valid &= ~(panel["limit_up"][0, ids] | panel["limit_down"][0, ids])
    strength = c[5] / c[60]
    if sustained:
        # v0.3 用五日均额衡量持续缩量，日内波动剔除隔夜跳空，降低趋势权重。
        amount = panel["amount"][:25, ids]
        ratio = amount[:5].mean(axis=0) / amount[5:].mean(axis=0)
        intraday = c[1:61] / panel["open"][1:61, ids] - 1
        values = np.sqrt(strength) * intraday.std(axis=0) / (1 + ratio)
    else:
        amount = panel["amount"][:21, ids]
        ratio = amount[0] / amount[1:].mean(axis=0)
        values = strength * r[1:61].std(axis=0) / (1 + ratio) ** 1.5
    result[ids[valid]] = values[valid]
    return result


def sustained_pullback(panel):
    return quiet_pullback(panel, sustained=True)


class QuietPullback(DailySelectionFactor):
    """统一回测的共同上限为 150，独立控制本路名额，避免误截其他通路。"""

    def select(self, panel):
        scores = super().select(panel)
        return dict(list(scores.items())[:10])


def create_factor(params, name):
    if "selection_limit" not in params:
        return DailySelectionFactor(name, score, params.get("top_k", 150))
    if params["selection_limit"] != 10 or params.get("top_k") != 150:
        raise ValueError("N-27 v0.2/v0.3 要求 selection_limit=10、top_k=150")
    scorer = sustained_pullback if params.get("sustained") else quiet_pullback
    return QuietPullback(name, scorer, 150)
