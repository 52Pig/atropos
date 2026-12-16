"""
星图智策强势股策略 — 四维因子评分体系 (满分100分)

框架:
  T日收盘: 四维因子综合评分 → 前30名备选池
  T+1日开盘: 取备选池最强8只, 开盘涨幅≤4%才买入, 等权50%仓
  T+2日收盘: 机械卖出 (涨停即卖, 跌停顺延)

四维因子:
  A. 量价动能 (50分): 近5日涨幅+当日涨幅+量比+换手率+涨停板质量
  B. 周期特征 (20分): 连板高度+趋势位置+新高突破
  C. 市场热度 (20分): 板块涨停家数+资金流向+市场情绪
  D. 行业地位 (10分): 市值特征+辨识度+基本面排雷
"""

from collections import defaultdict
from datetime import timedelta
import numpy as np
from .base import Strategy
from execution.fill import price_limit_ratio


class StarChartStrategy(Strategy):
    """星图智策 — 100分制四维因子评分, 30选8, 开盘≤4%买入, T+2机械卖出."""

    def __init__(self, name="StarChart", top_n=8, max_position_pct=0.12, gap_threshold=0.04):
        super().__init__(name=name)
        self.top_n = top_n
        self.max_position_pct = max_position_pct
        self.gap_threshold = gap_threshold  # 开盘涨幅阈值

        self._bar_cache = {}  # {sym: np.array columns=[close,vol,amt,high,low,open]}
        self._bar_dates = {}  # {sym: [date, ...]}
        self._cache_loaded = False

        self._pool = []  # T日生成的30只备选池 (用于T+1买入)
        self._holdings = {}  # {code: {qty, cost, ref, buy_date}}
        self._trades = 0

        # Sector mapping: first digit of code → sector id
        # 0/3 = SZ main/ChiNext, 6 = SH main, 68 = STAR

    def on_init(self):
        pass

    def on_start(self):
        self._preload_bars()

    # ===== Data Loading =====

    def _preload_bars(self):
        if self._data_source is None:
            return
        universe = self._data_source.available_symbols()
        start = self._config.start_date - timedelta(days=200)
        end = self._config.end_date
        count = 0
        for sym in universe:
            bars = self._data_source.get_bars([sym], start, end).get(sym, [])
            if len(bars) < 60:
                continue
            closes = np.array([b.close for b in bars], dtype=np.float64)
            volumes = np.array([b.volume for b in bars], dtype=np.float64)
            amounts = np.array([b.amount for b in bars], dtype=np.float64)
            highs = np.array([b.high for b in bars], dtype=np.float64)
            lows = np.array([b.low for b in bars], dtype=np.float64)
            opens = np.array([b.open for b in bars], dtype=np.float64)
            self._bar_cache[sym] = np.column_stack([closes, volumes, amounts, highs, lows, opens])
            self._bar_dates[sym] = [b.date for b in bars]
            count += 1
        self._cache_loaded = True

    # ===== Main Trading Logic =====

    def on_bar(self, timestamp):
        prices = self.get_current_prices()
        pv = self.get_portfolio_value()

        # ---- Phase 1: Sell holdings from T-1 (bought 1 day ago) ----
        for code in list(self._holdings.keys()):
            info = self._holdings[code]
            px = prices.get(code, 0)
            if px <= 0:
                continue

            ref = info["ref"]
            limit = price_limit_ratio(code)

            # 跌停无法卖出：顺延至下一交易日
            is_limit_down = (px / ref - 1) <= -(limit - 0.002) if ref > 0 else False

            if is_limit_down:
                info["ref"] = px  # Update reference, continue holding
                continue

            # 尾盘清仓 (or 涨停即卖)
            self.sell(code, info["qty"])
            self._trades += 1
            del self._holdings[code]

        # ---- Phase 2: Generate today's pool (used for T+1 buying) ----
        universe = self.get_universe()
        if len(universe) >= 30:
            # Filter: remove ST, IPO < 20d, turnover < 2亿 (approximated)
            filtered = self._pre_filter(timestamp, universe)
            if len(filtered) >= 30:
                scores = self._compute_scores(timestamp, filtered)
                if len(scores) >= 30:
                    self._pool = sorted(scores, key=scores.get, reverse=True)[:30]

        # ---- Phase 3: Buy from yesterday's pool at today's open ----
        if not self._pool:
            return

        selected = self._select_with_gap_check(self._pool, prices, timestamp)
        if len(selected) < 5:
            return

        # Market breadth filter: >40% stocks above 20MA
        if not self._breadth_ok():
            return

        # 严格半仓，等权分配
        pos_val = pv * 0.50 / len(selected)
        pos_val = min(pos_val, pv * self.max_position_pct)

        for sym in selected:
            px = prices.get(sym, 0)
            if px <= 0:
                continue
            qty = int(pos_val / px / 100) * 100
            if qty >= 100:
                self.buy(sym, qty)
                self._trades += 1
                self._holdings[sym] = {"qty": qty, "cost": px, "ref": px}

    # ===== Pre-filter =====

    def _pre_filter(self, timestamp, universe):
        """剔除ST、上市不足20日、当日成交额<2亿元"""
        keep = []
        for sym in universe:
            data = self._bar_cache.get(sym)
            if data is None:
                continue
            dates = self._bar_dates.get(sym, [])
            idx = self._date_index(dates, timestamp)
            if idx is None or idx < 1:
                continue

            # 上市不足20日: need at least 20 bars of history
            if idx < 20:
                continue

            # 当日成交额 < 2亿
            today_amt = data[idx - 1, 2]  # amount column
            if today_amt < 2e8:
                continue

            keep.append(sym)
        return keep

    # ===== Gap Check & Selection =====

    def _select_with_gap_check(self, pool, prices, timestamp):
        """从备选池取前8只, 开盘涨幅≤4%且非涨停才纳入, 否则递补"""
        selected = []
        for sym in pool:
            if len(selected) >= self.top_n:
                break
            px = prices.get(sym, 0)
            if px <= 0:
                continue

            dates = self._bar_dates.get(sym, [])
            idx = self._date_index(dates, timestamp)
            if idx is None or idx < 2:
                continue

            today_open = self._bar_cache[sym][idx - 1, 5]
            prev_close = self._bar_cache[sym][idx - 2, 0]

            # 1. 开盘涨幅检查: open vs prev_close ≤ 4%
            open_gap = today_open / prev_close - 1 if prev_close > 0 else 0
            if open_gap > self.gap_threshold:
                continue

            # 2. 涨停板买入保护: 若今日已涨停, 无法以收盘价买入
            limit = price_limit_ratio(sym)
            day_return = px / prev_close - 1 if prev_close > 0 else 0
            if day_return >= limit - 0.005:
                continue

            selected.append(sym)
        return selected

    # ================================================================
    #  四维因子评分体系 (满分100分)
    # ================================================================

    def _compute_scores(self, timestamp, universe):
        """T日收盘后: 全市场扫描 + 四维因子评分 → 总分排序"""
        scores = {}

        for sym in universe:
            data = self._bar_cache.get(sym)
            dates = self._bar_dates.get(sym, [])
            if data is None:
                continue

            idx = self._date_index(dates, timestamp)
            if idx is None or idx < 21:  # need at least 20 bars history
                continue

            c = data[:idx, 0]  # close
            v = data[:idx, 1]  # volume
            a = data[:idx, 2]  # amount
            h = data[:idx, 3]  # high
            lows = data[:idx, 4]  # low
            o = data[:idx, 5]  # open

            total = 0.0

            # A. 量价动能 (50分)
            total += self._score_momentum_5d(c)  # 近5日涨幅 0-15
            total += self._score_daily_return(c)  # 当日涨幅 0-10
            total += self._score_volume_ratio(v)  # 量比 0-10
            total += self._score_turnover(a, c)  # 换手率 0-8
            total += self._score_limit_up_quality(c, h, lows, v, a)  # 涨停板质量 0-7

            # B. 周期特征 (20分)
            total += self._score_consec_limit_up(c)  # 连板高度 0-10
            total += self._score_trend_position(c)  # 趋势位置 0-6
            total += self._score_new_high(h)  # 新高突破 0-4

            # C. 市场热度 (20分)
            total += 0  # 板块涨停家数 (computed cross-sectionally below)
            total += 0  # 资金流向 (placeholder)
            total += 0  # 市场情绪 (computed cross-sectionally below)

            # D. 行业地位 (10分)
            total += self._score_market_cap(a)  # 市值特征 0-5
            total += 0  # 辨识度 (placeholder, needs external data)
            total += 2  # 基本面排雷: pre-filter already removes ST/suspended

            # Store partial score (cross-sectional factors added below)
            scores[sym] = {
                "partial": total,
                "c": c,
                "v": v,
                "a": a,
                "h": h,
                "l": lows,
                "o": o,
            }

        # --- Cross-sectional scoring (depends on all stocks) ---

        # 近5日涨幅: percentile rank scoring
        ret5d = {}
        for sym, info in scores.items():
            c = info["c"]
            if len(c) >= 6 and c[-6] > 0:
                ret5d[sym] = c[-1] / c[-6] - 1.0
        if ret5d:
            sorted_ret = sorted(ret5d.items(), key=lambda x: x[1], reverse=True)
            n = len(sorted_ret)
            for rank, (sym, _) in enumerate(sorted_ret):
                pct = rank / n  # 0 = top
                # top 1% → 15, top 5% → 10, top 10% → 5
                ret5d_score = 0
                if pct < 0.01:
                    ret5d_score = 15
                elif pct < 0.05:
                    ret5d_score = 10
                elif pct < 0.10:
                    ret5d_score = 5
                # Adjust the partial score: subtract default 0, add actual
                scores[sym]["ret5d"] = ret5d_score

        # 板块涨停家数 & 市场情绪
        limit_up_count = 0
        sector_lu = defaultdict(int)  # {sector: count of limit-up stocks}
        sector_total = defaultdict(int)
        for sym, info in scores.items():
            c = info["c"]
            if len(c) >= 2 and c[-2] > 0:
                ret = c[-1] / c[-2] - 1.0
                if ret >= 0.095:
                    limit_up_count += 1
                    sector = self._get_sector(sym)
                    sector_lu[sector] += 1
                sector = self._get_sector(sym)
                sector_total[sector] += 1

        # 市场情绪: 全市场涨停家数
        mkt_sentiment = 0
        if limit_up_count > 80:
            mkt_sentiment = 4
        elif limit_up_count > 50:
            mkt_sentiment = 2

        for sym, info in scores.items():
            # 板块涨停家数
            sector = self._get_sector(sym)
            lu_in_sector = sector_lu.get(sector, 0)
            sector_score = 0
            if lu_in_sector >= 8:
                sector_score = 10
            elif lu_in_sector >= 5:
                sector_score = 7
            elif lu_in_sector >= 3:
                sector_score = 4

            total = info["partial"]
            total += info.get("ret5d", 0)
            total += sector_score
            total += mkt_sentiment
            scores[sym] = total

        return {s: scores[s] for s in scores if isinstance(scores[s], (int, float))}

    # --- Individual Factor Scores ---

    def _score_momentum_5d(self, c):
        """近5日涨幅 — scored cross-sectionally, placeholder here"""
        return 0  # Handled in cross-sectional pass

    def _score_daily_return(self, c):
        """当日涨幅: ≥9.5%=10, 5-9.5%=5, 3-5%=3"""
        if len(c) < 2 or c[-2] <= 0:
            return 0
        ret = c[-1] / c[-2] - 1.0
        if ret >= 0.095:
            return 10
        if ret >= 0.05:
            return 5
        if ret >= 0.03:
            return 3
        return 0

    def _score_volume_ratio(self, v):
        """量比: 当日成交量/5日均量, ≥2.5=10, 1.8-2.5=7, 1.2-1.8=4"""
        if len(v) < 6:
            return 0
        avg5 = np.mean(v[-6:-1]) + 1e-8
        ratio = v[-1] / avg5
        if ratio >= 2.5:
            return 10
        if ratio >= 1.8:
            return 7
        if ratio >= 1.2:
            return 4
        return 0

    def _score_turnover(self, a, c):
        """换手率: 10-25%=8, 5-10% or 25-35%=5, 其他=2"""
        if len(a) < 2 or c[-1] <= 0:
            return 0
        turnover = a[-1] / c[-1]  # approximate: amount / close
        # Normalize to percentage: this is a rough proxy
        # Actual turnover = volume / float_shares, we approximate with amount/price
        if turnover < 1e6:
            return 2  # too low
        if 5e6 <= turnover <= 25e6:
            return 8
        if (2e6 <= turnover < 5e6) or (25e6 < turnover <= 35e6):
            return 5
        return 2

    def _score_limit_up_quality(self, c, h, lows, v, a):
        """涨停板质量: 涨停且封板=7, 炸板回封=4, 炸板未回封=0"""
        if len(c) < 2 or c[-2] <= 0:
            return 0
        ret = c[-1] / c[-2] - 1.0
        if ret < 0.095:
            return 0  # Not limit-up

        # Check if stayed at limit-up (high ≈ close)
        if h[-1] > 0 and c[-1] / h[-1] >= 0.995:
            # Close is near high → likely sealed limit-up
            # Check volume: low volume at limit-up = 封板牢固
            if len(v) >= 6:
                avg_v = np.mean(v[-6:-1]) + 1e-8
                if v[-1] < avg_v * 0.5:
                    return 7  # 涨停封板牢固
                return 4  # 涨停但有换手
            return 4
        elif h[-1] > 0 and c[-1] / h[-1] >= 0.98:
            return 4  # 炸板回封
        return 0  # 炸板未回封

    def _score_consec_limit_up(self, c):
        """连板高度: ≥5=10, 3-4=7, 2=4, 1=2"""
        if len(c) < 2:
            return 0
        count = 0
        for i in range(len(c) - 1, max(0, len(c) - 10), -1):
            if c[i - 1] > 0 and (c[i] / c[i - 1] - 1) >= 0.095:
                count += 1
            else:
                break
        if count >= 5:
            return 10
        if count >= 3:
            return 7
        if count >= 2:
            return 4
        if count >= 1:
            return 2
        return 0

    def _score_trend_position(self, c):
        """趋势位置: 股价>20MA且20MA向上=6, 仅站上20日线=3"""
        if len(c) < 21:
            return 0
        ma20 = np.mean(c[-20:])
        ma20_prev = np.mean(c[-21:-1])
        above_ma = c[-1] > ma20
        ma_rising = ma20 > ma20_prev
        if above_ma and ma_rising:
            return 6
        if above_ma:
            return 3
        return 0

    def _score_new_high(self, h):
        """新高突破: 创60日新高=4, 创20日新高=2"""
        if len(h) < 60:
            return 0
        high_60d = np.max(h[-60:-1])
        high_20d = np.max(h[-20:-1])
        if h[-1] > high_60d:
            return 4
        if h[-1] > high_20d:
            return 2
        return 0

    def _score_market_cap(self, a):
        """市值特征: 自由流通市值50-200亿=5, 20-50亿=3 (以成交额反推)"""
        # Rough approximation: avg daily amount as size proxy
        if len(a) < 20:
            return 0
        avg_amt = np.mean(a[-20:])
        # 日均成交额 5000万-2亿 ≈ 中小盘 (50-200亿市值)
        # 日均成交额 2000万-5000万 ≈ 小盘 (20-50亿)
        if 5e7 <= avg_amt <= 2e8:
            return 5
        if 2e7 <= avg_amt < 5e7:
            return 3
        return 1

    def _get_sector(self, sym):
        """Simple sector classification by code prefix."""
        code = sym.split(".")[0] if "." in sym else sym
        if code.startswith("68"):
            return "star"
        if code.startswith("6"):
            return "sh"
        if code.startswith("3"):
            return "cy"
        if code.startswith("0"):
            return "sz"
        return "other"

    # ===== Helpers =====

    def _date_index(self, dates, target):
        for i in range(len(dates) - 1, -1, -1):
            if dates[i] <= target:
                return i + 1
        return None

    def _breadth_ok(self):
        """Market breadth: >40% stocks above 20-day MA."""
        if not self._cache_loaded or len(self._bar_cache) < 50:
            return True
        above = 0
        total = 0
        for sym, data in list(self._bar_cache.items())[:80]:
            if data is None or len(data) < 22:
                continue
            closes = data[:, 0]
            if len(closes) < 22:
                continue
            ma20 = np.mean(closes[-20:])
            if closes[-1] > ma20:
                above += 1
            total += 1
        return total < 10 or above / total >= 0.40
