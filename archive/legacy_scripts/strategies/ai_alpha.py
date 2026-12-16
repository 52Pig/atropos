"""
AI Alpha Strategy — 纯模型预测选股, 2日持有期.

使用 Hephaestus-Forge 多目标预测模型:
  - 预测目标: 未来2个交易日收益
  - 策略: 每日选 top_n, 等权买入, 持有2天后卖出
  - 半仓运行, 每日只买卖, 无止损止盈
"""

from datetime import timedelta
import os
import pandas as pd
from .base import Strategy


class AIAlphaStrategy(Strategy):
    """AI 模型选股, 日频轮动, 持有2天 (匹配2日预测)."""

    def __init__(
        self, top_n=10, max_position_pct=0.10, name="AIAlpha", rank_by="composite", hold_days=2
    ):
        super().__init__(name=name)
        self.top_n = top_n
        self.max_position_pct = max_position_pct
        self.rank_by = rank_by
        self.hold_days = hold_days
        self._holdings = {}  # {code: {qty, cost, ref, buy_ts}}
        self._trades = 0
        self._pred_by_date = None
        self._close_cache = {}

    def on_init(self):
        self._load_predictions()

    def on_start(self):
        self._preload_bars()

    def _preload_bars(self):
        if self._data_source is None:
            return
        universe = self._data_source.available_symbols()
        start = self._config.start_date - timedelta(days=5)
        end = self._config.end_date
        count = 0
        for sym in universe:
            bars = self._data_source.get_bars([sym], start, end).get(sym, [])
            if bars:
                self._close_cache[sym] = {b.date: b.close for b in bars}
                count += 1
        print(f"[{self.name}] 预加载 {count} 只股票K线数据")

    def _load_predictions(self):
        csv_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data", "ai_predictions_2026.csv"
        )
        if not os.path.exists(csv_path):
            return
        df = pd.read_csv(csv_path)
        df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d").dt.date

        rank_col_map = {
            "composite": "composite_score",
            "return_5pct": "pred_next_2d_return_over_5pct",
            "simple_return": "pred_next_2d_simple_return",
            "rank_score": "pred_next_2d_rank_score",
            "drawdown": "pred_next_2d_7d_max_drawdown",
            "limit_up": "pred_has_limit_in_next_3d",
            "composite_rev": "composite_score",
            "rank_rev": "pred_next_2d_rank_score",
            "dd_rev": "pred_next_2d_7d_max_drawdown",  # 低回撤=好, 需要升序
        }
        self._rank_col = rank_col_map.get(self.rank_by, "composite_score")
        # ascending for: reverse variants, drawdown (lower is better)
        self._ascending = self.rank_by in ("composite_rev", "rank_rev", "dd_rev", "drawdown")

        self._pred_by_date = {}
        for d, grp in df.groupby("date"):
            self._pred_by_date[d] = grp.sort_values(self._rank_col, ascending=self._ascending)
        dates = sorted(self._pred_by_date.keys())
        print(
            f"[{self.name}] 加载: {len(df)}行 {len(dates)}天, rank={self.rank_by}, hold={self.hold_days}d"
        )

    def on_bar(self, timestamp):
        pv = self.get_portfolio_value()

        # ---- Phase 1: Sell holdings that have been held for hold_days ----
        for code in list(self._holdings.keys()):
            info = self._holdings[code]
            days_held = (timestamp - info["buy_ts"]).days
            if days_held < self.hold_days:
                continue  # Not time to sell yet

            px = self._close_cache.get(code, {}).get(timestamp, 0)
            if px <= 0:
                continue
            # 跌停顺延
            if info["ref"] > 0 and (px / info["ref"] - 1) <= -0.098:
                info["ref"] = px
                continue
            self.sell(code, info["qty"])
            self._trades += 1
            del self._holdings[code]

        # ---- Phase 2: AI 选股 ----
        if self._pred_by_date is None:
            return

        day_data = self._pred_by_date.get(timestamp)
        if day_data is None or len(day_data) < self.top_n:
            return

        selected = day_data["stock_code"].tolist()[: self.top_n]

        # ---- Phase 3: 等权买入 ----
        pos_val = pv * 0.50 / len(selected)
        pos_val = min(pos_val, pv * self.max_position_pct)

        for sym_with_suffix in selected:
            sym = sym_with_suffix.split(".")[0] if "." in sym_with_suffix else sym_with_suffix
            px = self._close_cache.get(sym, {}).get(timestamp, 0)
            if px <= 0:
                continue

            # 涨停不买
            bar = self._data_source.get_bar(sym, timestamp) if self._data_source else None
            if bar and bar.open > 0 and bar.close / bar.open - 1 >= 0.095:
                continue

            qty = int(pos_val / px / 100) * 100
            if qty >= 100:
                self.buy(sym, qty)
                self._trades += 1
                self._holdings[sym] = {"qty": qty, "cost": px, "ref": px, "buy_ts": timestamp}
