"""日线召回公共接口。只接收截至信号日的行情，不访问标签、候选目录或其他策略。"""

from datetime import timedelta
import numpy as np
from .base import Factor

WINDOW = 70
PREFIXES = ("000", "001", "002", "003", "600", "601", "603", "605")


def main_board(symbol):
    return len(symbol) == 6 and symbol.isdigit() and symbol.startswith(PREFIXES)


def prepare_window(bars, normal, cap, symbols, signal_date=None):
    """日期正序的 70 天原价转成倒序信号窗口。缺行、非正常交易和异常价格均不可压缩跳过。"""
    if bars.shape != (WINDOW, len(symbols), 8) or normal.shape != bars.shape[:2]:
        raise ValueError("Expected 70 aligned trading days")
    opening, high, low, close, volume, amount, weight, prev = bars[::-1].transpose(2, 0, 1)
    # 原始 PIT 还原存在微小浮点误差，先转成整数分。正数乘 1.10 后加半档再向下取整即 ROUND_HALF_UP。
    cents = np.floor(close * 100 + 0.5)
    ref = np.floor(prev * 100 + 0.5)
    upper = np.maximum(ref + 1, (11 * ref + 5) // 10)
    lower = np.minimum(ref - 1, (9 * ref + 5) // 10)
    good = normal[::-1] & np.isfinite(weight) & (weight > 0)
    for field in (opening, high, low, close, volume, amount, prev):
        good &= np.isfinite(field) & (field > 0)
    good &= (low <= np.minimum(opening, close) + 0.001) & (
        high >= np.maximum(opening, close) - 0.001
    )
    good &= (np.floor(high * 100 + 0.5) <= upper) & (np.floor(low * 100 + 0.5) >= lower)
    eligible = good.all(axis=0)
    # 不合格列用安全占位，禁止 NaN 进入分母或参与截面评分。
    return dict(
        symbols=symbols,
        signal_date=signal_date,
        high=np.where(eligible, high * weight, 1.0),
        low=np.where(eligible, low * weight, 1.0),
        eligible=eligible,
        open=np.where(eligible, opening * weight, 1.0),
        close=np.where(eligible, close * weight, 1.0),
        raw_close=cents / 100,
        volume=volume,
        amount=amount,
        limit_down=cents == lower,
        limit_up=cents == upper,
        market_cap=cap,
    )


class DailySelectionFactor(Factor):
    """共用 70 日数据契约，各策略自行给出分数。按代码稳定打破并列，按通路上限截取。"""

    def __init__(self, name, score, top_k=100):
        if not 1 <= top_k <= 150:
            raise ValueError("Invalid daily route limit")
        self.top_k = top_k
        super().__init__(name)
        self.score = score

    def select(self, panel):
        values = self.score(panel)
        symbols = panel["symbols"]
        valid = np.flatnonzero(panel["eligible"] & np.isfinite(values))
        order = sorted(valid, key=lambda j: (-values[j], symbols[j]))[: self.top_k]
        return {symbols[j]: float(values[j]) for j in order}

    def preprocess(self, values):
        return values

    def compute(self, universe, date, data_source):
        """单日接口和批量回放调用相同的窗口校验和选股函数。"""
        days = data_source.get_trading_days(date - timedelta(days=180), date)[-WINDOW:]
        if len(days) != WINDOW or days[-1] != date:
            return {}
        symbols = sorted(set(filter(main_board, universe)))
        bars = np.full((WINDOW, len(symbols), 8), np.nan)
        normal = np.zeros(bars.shape[:2], bool)
        history = data_source.get_bars(symbols, days[0], date)
        caps = data_source.get_fundamentals(symbols, date, ["market_cap", "is_st"])
        for j, s in enumerate(symbols):
            rows = history.get(s, [])
            if [b.date for b in rows] != days:
                continue
            for i, b in enumerate(rows):
                if b.price_mode != "raw":
                    raise ValueError("Raw daily bars required")
                bars[i, j] = (
                    b.open,
                    b.high,
                    b.low,
                    b.close,
                    b.volume,
                    b.amount,
                    b.adj_factor,
                    b.prev_close,
                )
                normal[i, j] = not (
                    data_source.get_is_st(s, b.date) or data_source.get_is_suspended(s, b.date)
                )
            normal[0, j] &= (
                data_source.get_fundamentals([s], days[0], ["is_st"]).get(s, {}).get("is_st")
                is not None
            )
        cap = np.array([caps.get(s, {}).get("market_cap", np.nan) for s in symbols], float) / 1e8
        return self.select(prepare_window(bars, normal, cap, symbols, date))
