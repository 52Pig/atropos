"""N-26 收盘后确认压力突破或上升趋势中的支撑回踩。"""

import hashlib
from pathlib import Path

import numpy as np

from backtest.recall_pipeline.intraday_price_elasticity_audit import SLOT_INDEX, _loads
from .daily_selection import DailySelectionFactor
from .recall_multi_period_discount import TrendBandFactor


def _latest_pivot(prices, reducer):
    # 倒序第 0 行是 T。候选中心 T-3 至 T-20，最近的右侧确认日为 T-1。
    windows = np.lib.stride_tricks.sliding_window_view(prices[1:23], 5, axis=0)
    centers = prices[3:21]
    pivots = centers == reducer(windows, axis=2)
    recent = centers[pivots.argmax(axis=0), np.arange(prices.shape[1])]
    return np.where(pivots.any(axis=0), recent, np.nan)


def _daily_context(panel):
    high, low, close = panel["high"], panel["low"], panel["close"]
    previous = close[2:22]
    atr = (np.maximum(high[1:21], previous) - np.minimum(low[1:21], previous)).mean(axis=0)
    ma20 = close[:20].mean(axis=0)
    ma60 = close[:60].mean(axis=0)
    resistance = _latest_pivot(high, np.max)
    support = _latest_pivot(low, np.min)
    spread = high[0] - low[0]
    location = np.divide(close[0] - low[0], spread, out=np.zeros_like(spread), where=spread > 0)
    valid = (
        panel["eligible"]
        & ~panel["limit_up"][0]
        & (atr > 0)
        & (close[0] > ma20)
        & (ma20 > ma60)
        & (close[0] > close[60])
        & (close[0] > close[20])
        & (location >= 0.75)
        & (support < resistance)
        & (close[0] - support <= 4 * atr)
        & (close[1] <= resistance)
        & (close[0] - resistance >= 0.1 * atr)
        & (close[0] - resistance <= 1.5 * atr)
    )
    return valid, resistance, atr, location


def _minute_confirmation(close, low, volume, resistance, atr):
    """只看当日，首次上穿、量能回落和回踩必须先后发生。"""
    crosses = np.flatnonzero((close[1:] > resistance) & (close[:-1] <= resistance)) + 1
    if not crosses.size:
        return None
    cross = int(crosses[0])
    if cross < 20 or cross + 6 > close.size:
        return None
    if np.ptp(close[cross - 20 : cross]) > 0.5 * atr:
        return None
    before = volume[cross - 20 : cross].mean()
    breakout = volume[cross : cross + 3].mean()
    if before <= 0 or breakout <= before:
        return None
    peak = close[cross : cross + 3].max()
    threshold = resistance + 0.05 * atr
    after = low[cross + 3 :]
    if peak < threshold or after.min() < resistance - 0.15 * atr:
        return None
    touches = np.flatnonzero((after <= threshold) & (after < peak))
    if not touches.size:
        return None
    touch = cross + 3 + int(touches[0])
    if touch + 3 > close.size:
        return None
    pullback = volume[touch : touch + 3].mean()
    if not 0 < pullback < breakout:
        return None
    if (close[cross:] > resistance).mean() < 0.5 or close[-1] <= threshold:
        return None
    if not close[-1] > close[-12:].mean() > close[-55:].mean():
        return None
    return min(3.0, breakout / before) * (1.0 - pullback / breakout)


def _support_context(panel):
    """昨日确定均线与波动尺度，今日收盘后核验回踩和剩余空间。"""
    high, low, close = panel["high"], panel["low"], panel["close"]
    previous = close[2:22]
    atr = (np.maximum(high[1:21], previous) - np.minimum(low[1:21], previous)).mean(axis=0)
    ma10 = close[1:11].mean(axis=0)
    ma20 = close[1:21].mean(axis=0)
    ma60 = close[1:61].mean(axis=0)
    support = np.where(abs(low[0] - ma10) <= abs(low[0] - ma20), ma10, ma20)
    room = high[1:11].max(axis=0) / close[0] - 1
    volatility = atr / close[1]
    volume = np.where(panel["eligible"], panel["volume"][:11], 1.0)
    ratio = volume[0] / volume[1:].mean(axis=0)
    valid = (
        panel["eligible"]
        & ~panel["limit_up"][0]
        & (ma10 > ma20)
        & (ma20 > ma60)
        & (ma20 > close[6:26].mean(axis=0))
        & (volatility >= 0.03)
        & (room >= 0.05)
        & (ratio <= 0.9)
        & (low[0] >= support - 0.25 * atr)
        & (close[0] >= support)
        & (close[0] <= support + 0.8 * atr)
        & (close[0] - low[0] <= 0.8 * atr)
    )
    return valid, support, atr, room * volatility * (1 - ratio)


def _support_confirmation(close, low, volume, support, atr):
    """两次实际试探之间须有反弹，连续横盘只算一次。"""
    if low.min() < support - 0.25 * atr or close[-10:].mean() <= support:
        return None
    if close[-1] <= support + 0.1 * atr:
        return None
    traded = volume > 0
    touches = np.flatnonzero(traded & (abs(low - support) <= 0.15 * atr))
    if touches.size < 2:
        return None
    first = touches[0]
    rebounds = np.flatnonzero(traded & (close > support + 0.25 * atr))
    rebounds = rebounds[rebounds > first]
    if not rebounds.size:
        return None
    second = touches[(touches >= first + 10) & (touches > rebounds[0])]
    if not second.size or second[0] >= close.size - 10:
        return None
    if low[second[0]] < low[first] - 0.05 * atr:
        return None
    return 1.0


def _strict_support_context(panel):
    valid, support, atr, score = _support_context(panel)
    close, high, volume = panel["close"], panel["high"], panel["volume"]
    ma20 = close[1:21].mean(axis=0)
    ratio = volume[0] / volume[1:11].mean(axis=0)
    valid &= (
        (close[0] > ma20)
        & (close[0] - support <= 0.5 * atr)
        & (ratio <= 0.75)
        & (high[1:11].max(axis=0) / close[0] - 1 >= 0.08)
        & (close[0] / close[20] - 1 > 0)
    )
    return valid, support, atr, score


def _strict_support_confirmation(close, low, volume, support, atr):
    if low.min() < support - 0.15 * atr or close[-10:].mean() <= support + 0.05 * atr:
        return None
    if close[-1] <= support + 0.2 * atr:
        return None
    traded = volume > 0
    touches = np.flatnonzero(traded & (abs(low - support) <= 0.1 * atr))
    if touches.size < 2:
        return None
    first = int(touches[0])
    rebounds = np.flatnonzero(traded & (close > support + 0.35 * atr))
    rebounds = rebounds[rebounds > first]
    if not rebounds.size:
        return None
    second = touches[(touches >= first + 15) & (touches > rebounds[0])]
    if not second.size or second[0] >= close.size - 10:
        return None
    second = int(second[0])
    if low[second] < low[first] or volume[second] > volume[first]:
        return None
    return 1.0


def _ultra_support_context(panel):
    valid, support, atr, score = _strict_support_context(panel)
    close, high, volume = panel["close"], panel["high"], panel["volume"]
    ratio = volume[0] / volume[1:11].mean(axis=0)
    valid &= (
        (close[0] - support <= 0.3 * atr)
        & (ratio <= 0.6)
        & (high[1:11].max(axis=0) / close[0] - 1 >= 0.1)
        & (close[0] / close[20] - 1 >= 0.05)
    )
    return valid, support, atr, score


def _ultra_support_confirmation(close, low, volume, support, atr):
    if low.min() < support - 0.1 * atr or close[-10:].mean() <= support + 0.1 * atr:
        return None
    if close[-1] <= support + 0.3 * atr:
        return None
    traded = volume > 0
    touches = np.flatnonzero(traded & (abs(low - support) <= 0.075 * atr))
    if touches.size < 2:
        return None
    first = int(touches[0])
    rebounds = np.flatnonzero(traded & (close > support + 0.45 * atr))
    rebounds = rebounds[rebounds > first]
    if not rebounds.size:
        return None
    second = touches[(touches >= first + 20) & (touches > rebounds[0])]
    if not second.size or second[0] >= close.size - 10:
        return None
    second = int(second[0])
    if low[second] < low[first] or volume[second] > 0.75 * volume[first]:
        return None
    return 1.0


def _mid_support_context(panel):
    valid, support, atr, score = _strict_support_context(panel)
    close, high, volume = panel["close"], panel["high"], panel["volume"]
    ratio = volume[0] / volume[1:11].mean(axis=0)
    valid &= (
        (close[0] - support <= 0.4 * atr)
        & (ratio <= 0.7)
        & (high[1:11].max(axis=0) / close[0] - 1 >= 0.09)
        & (close[0] / close[20] - 1 >= 0.03)
    )
    return valid, support, atr, score


def _v036_support_context(panel):
    valid, support, atr, score = _strict_support_context(panel)
    close, high, volume = panel["close"], panel["high"], panel["volume"]
    ratio = volume[0] / volume[1:11].mean(axis=0)
    valid &= (
        (close[0] - support <= 0.35 * atr)
        & (ratio <= 0.65)
        & (high[1:11].max(axis=0) / close[0] - 1 >= 0.095)
        & (close[0] / close[20] - 1 >= 0.04)
    )
    return valid, support, atr, score


def _v037_support_context(panel):
    valid, support, atr, score = _strict_support_context(panel)
    close, high, volume = panel["close"], panel["high"], panel["volume"]
    ratio = volume[0] / volume[1:11].mean(axis=0)
    valid &= (
        (close[0] - support <= 0.33 * atr)
        & (ratio <= 0.63)
        & (high[1:11].max(axis=0) / close[0] - 1 >= 0.095)
        & (close[0] / close[20] - 1 >= 0.04)
    )
    return valid, support, atr, score


def _session(record, day):
    """沿用 R-10 的日期、PIT 元数据、时段和 OHLC 检查，成交量按同一槽位对齐。"""
    if not isinstance(record.get("d"), list) or any(
        not isinstance(row, list) or not row for row in record["d"]
    ):
        return None
    close, _, low, duplicate = TrendBandFactor._parse(record, day)
    if duplicate or not np.isfinite(close).all():
        return None
    volume = np.full(close.shape, np.nan)
    prefix = day.strftime("%Y%m%d")
    for row in record["d"]:
        stamp = str(row[0])
        slot = SLOT_INDEX.get(stamp[8:12])
        if slot is None or stamp != prefix + stamp[8:12] + "00":
            continue
        if len(row) < 6 or not np.isnan(volume[slot]):
            return None
        try:
            volume[slot] = float(row[5])
        except (ValueError, TypeError, OverflowError):
            return None
    if not np.isfinite(volume).all() or (volume < 0).any():
        return None
    return close, low, volume


class BreakoutRetestFactor(DailySelectionFactor):
    minute_dependencies = (TrendBandFactor, _loads)
    context = staticmethod(_daily_context)
    confirm = staticmethod(_minute_confirmation)

    def __init__(self, name, root, top_k):
        super().__init__(name, self._score, top_k)
        self.root = root
        self.minute_rejects = {}

    def _score(self, panel):
        day = panel["signal_date"]
        path = self.root / f"{day:%Y}" / f"hs_quant_base_{day:%Y%m%d}.json"
        valid, level, atr, strength = self.context(panel)
        wanted = {panel["symbols"][j].encode("ascii"): j for j in np.flatnonzero(valid)}
        scores = np.full(valid.size, np.nan)
        seen = set()
        invalid = 0
        digest = hashlib.sha256()
        with path.open("rb", buffering=1024 * 1024) as stream:
            for line in stream:
                digest.update(line)
                # 转换清单中每行只有一只股票。先读六位代码，跳过未通过日线条件的分钟数组。
                if not line.startswith(b'{"') or line[8:10] != b'":':
                    raise ValueError(f"Unexpected PIT record in {path}")
                code = line[2:8]
                if code not in wanted:
                    continue
                if code in seen:
                    raise ValueError(f"Duplicate PIT record for {code!r} on {day}")
                seen.add(code)
                j = wanted[code]
                values = _session(_loads(line)[panel["symbols"][j]], day)
                if values is None:
                    invalid += 1
                    continue
                confirmation = self.confirm(*values, level[j], atr[j])
                if confirmation is not None:
                    scores[j] = strength[j] * confirmation
        expected = panel.get("minute_sha256")
        if expected is not None and digest.hexdigest() != expected:
            raise ValueError(f"PIT checksum mismatch on {day}")
        self.minute_rejects = {"missing_minute": len(wanted) - len(seen), "bad_minute": invalid}
        return scores


class SupportRetestFactor(BreakoutRetestFactor):
    context = staticmethod(_support_context)
    confirm = staticmethod(_support_confirmation)


class StrictSupportRetestFactor(SupportRetestFactor):
    context = staticmethod(_strict_support_context)
    confirm = staticmethod(_strict_support_confirmation)


class UltraSupportRetestFactor(StrictSupportRetestFactor):
    context = staticmethod(_ultra_support_context)
    confirm = staticmethod(_ultra_support_confirmation)


class MidSupportRetestFactor(StrictSupportRetestFactor):
    context = staticmethod(_mid_support_context)
    confirm = staticmethod(_strict_support_confirmation)


class V036SupportRetestFactor(StrictSupportRetestFactor):
    context = staticmethod(_v036_support_context)
    confirm = staticmethod(_strict_support_confirmation)


class V037SupportRetestFactor(StrictSupportRetestFactor):
    context = staticmethod(_v037_support_context)
    confirm = staticmethod(_strict_support_confirmation)


class MarketPullbackFactor(SupportRetestFactor):
    @staticmethod
    def context(panel):
        valid, support, atr, score = _support_context(panel)
        eligible = panel["eligible"]
        close = panel["close"]
        falling = eligible & (close[0] < close[1])
        broad_decline = 3 * falling.sum() >= 2 * eligible.sum()
        active = panel["limit_up"][1:21].any(axis=0) & (atr >= 0.05 * close[1])
        return valid & broad_decline & active, support, atr, score


class ConcurrentSupportFactor(V036SupportRetestFactor):
    """同日主板至少两只通过本路筛选，数量在截断和标签关联前确定。"""

    def _score(self, panel):
        scores = super()._score(panel)
        if np.isfinite(scores).sum() < 2:
            scores.fill(np.nan)
        return scores


def create_factor(params, name):
    root = params.get("minute_data_root")
    if not root or not Path(root).is_dir():
        raise ValueError("A valid minute_data_root is required")
    mode = params.get("mode", "breakout")
    models = {
        "breakout": BreakoutRetestFactor,
        "support": SupportRetestFactor,
        "support_strict": StrictSupportRetestFactor,
        "support_ultra": UltraSupportRetestFactor,
        "support_mid": MidSupportRetestFactor,
        "support_v036": V036SupportRetestFactor,
        "support_v037": V037SupportRetestFactor,
        "support_v038": ConcurrentSupportFactor,
        "support_v05": MarketPullbackFactor,
    }
    if mode not in models:
        raise ValueError(f"Unknown N-26 mode: {mode}")
    return models[mode](name, Path(root), params.get("top_k", 150))
