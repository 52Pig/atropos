"""
Daily Overnight Gap Strategy — uses minute data, themes, technicals.
Rebalances DAILY. Buys at close, sells at next open.
Predicts overnight gaps using afternoon patterns.
"""

import csv
import json
import logging
import os
import glob
from collections import defaultdict
from datetime import timedelta
import numpy as np

from .base import Strategy

logger = logging.getLogger(__name__)

QUANT_DIR = r"D:\tool\dataset\quant_data"
THEME_CSV = r"D:\tool\dataset\kpl_all_sector_stocks_details.csv"


class DailyRotationStrategy(Strategy):
    """Daily overnight gap prediction with themes + minute + technicals."""

    def __init__(
        self,
        top_n=25,
        max_position_pct=0.025,
        cash_buffer=0.15,
        stop_loss_pct=0.03,
        daily_loss_stop=0.02,
        loss_freeze_days=3,
        portfolio_dd_stop=0.12,
        portfolio_dd_freeze=10,
        name="DailyRotation",
    ):
        super().__init__(name=name)
        self.top_n = top_n
        self.max_position_pct = max_position_pct
        self.cash_buffer = cash_buffer
        self.stop_loss_pct = stop_loss_pct
        self.daily_loss_stop = daily_loss_stop
        self.loss_freeze_days = loss_freeze_days
        self.portfolio_dd_stop = portfolio_dd_stop
        self.portfolio_dd_freeze = portfolio_dd_freeze

        self._bar_cache = {}
        self._bar_dates = {}
        self._cache_loaded = False
        self._entry_prices = {}
        self._peak_nav = 0.0
        self._dd_frozen_until = None
        self._daily_loss_frozen = None
        self._prev_nav = None
        self._trades_today = 0

        # Theme data
        self._stock_themes = defaultdict(list)
        self._theme_stocks = defaultdict(list)

        # Minute data index
        self._minute_files = {}

    def on_init(self):
        logger.info(
            f"DailyRotation: top_n={self.top_n}, daily_loss_stop={self.daily_loss_stop:.0%}"
        )

    def on_start(self):
        self._load_theme_data()
        self._preload_bars()
        self._preload_minute_index()

    # ========== Data Loading ==========

    def _load_theme_data(self):
        if not os.path.exists(THEME_CSV):
            return
        with open(THEME_CSV, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                c = row.get("股票代码", "").strip()
                t = row.get("题材名称", "").strip()
                if c and t:
                    self._stock_themes.setdefault(c, []).append(t)
                    self._theme_stocks.setdefault(t, []).append(c)
        for t in self._theme_stocks:
            self._theme_stocks[t] = list(set(self._theme_stocks[t]))
        logger.info(f"Themes: {len(self._theme_stocks)}, stocks: {len(self._stock_themes)}")

    def _preload_bars(self):
        if self._data_source is None:
            return
        universe = self._data_source.available_symbols()
        start = self._config.start_date - timedelta(days=120)
        end = self._config.end_date
        count = 0
        for sym in universe:
            bars = self._data_source.get_bars([sym], start, end).get(sym, [])
            if len(bars) < 30:
                continue
            self._bar_cache[sym] = np.column_stack(
                [
                    np.array([b.close for b in bars], dtype=np.float64),
                    np.array([b.volume for b in bars], dtype=np.float64),
                    np.array([b.amount for b in bars], dtype=np.float64),
                    np.array([b.high for b in bars], dtype=np.float64),
                    np.array([b.low for b in bars], dtype=np.float64),
                    np.array([b.open for b in bars], dtype=np.float64),
                ]
            )
            self._bar_dates[sym] = [b.date for b in bars]
            count += 1
        self._cache_loaded = True
        logger.info(f"Bar data: {count} stocks")

    def _preload_minute_index(self):
        for f in sorted(glob.glob(os.path.join(QUANT_DIR, "hs_quant_base_*.json"))):
            d = os.path.basename(f).split("_")[-1].split(".")[0]
            self._minute_files[d] = f
        logger.info(f"Minute data: {len(self._minute_files)} dates")

    def _load_minute_day(self, date_str):
        fpath = self._minute_files.get(date_str)
        if not fpath:
            return {}
        data = {}
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    for code, sd in obj.items():
                        bars = sd.get("d", [])
                        if len(bars) < 200:
                            continue
                        closes = [b[4] for b in bars]
                        opens = [b[1] for b in bars]
                        highs = [b[2] for b in bars]
                        lows = [b[3] for b in bars]
                        volumes = [b[5] for b in bars]
                        amounts = [b[6] for b in bars]
                        data[code] = {
                            "closes": closes,
                            "opens": opens,
                            "highs": highs,
                            "lows": lows,
                            "volumes": volumes,
                            "amounts": amounts,
                        }
                except (json.JSONDecodeError, AttributeError, IndexError, TypeError, ValueError):
                    pass
        return data

    # ========== Main Loop ==========

    def on_bar(self, timestamp):
        pv = self.get_portfolio_value()

        # Portfolio DD stop
        if pv > self._peak_nav:
            self._peak_nav = pv
        if self._peak_nav > 0 and self.portfolio_dd_stop > 0:
            dd = (self._peak_nav - pv) / self._peak_nav
            if dd >= self.portfolio_dd_stop:
                if self._dd_frozen_until is None:
                    self._dd_frozen_until = self._advance_days(timestamp, self.portfolio_dd_freeze)
                    self._go_to_cash(timestamp)
                    logger.warning(f"DD stop: {dd:.2%}")
                return
        if self._dd_frozen_until is not None:
            if timestamp < self._dd_frozen_until:
                for sym, pos in self.get_positions().items():
                    if pos.settled_quantity > 0:
                        self.sell(sym, pos.settled_quantity)
                return
            self._dd_frozen_until = None
            self._peak_nav = pv

        # Daily loss circuit breaker
        if self._prev_nav is not None and self._prev_nav > 0:
            daily_ret = (pv - self._prev_nav) / self._prev_nav
            if daily_ret < -self.daily_loss_stop:
                self._daily_loss_frozen = self._advance_days(timestamp, self.loss_freeze_days)
                self._go_to_cash(timestamp)
                logger.warning(f"Daily loss stop: {daily_ret:.2%}, frozen {self.loss_freeze_days}d")
        self._prev_nav = pv
        if self._daily_loss_frozen is not None:
            if timestamp < self._daily_loss_frozen:
                for sym, pos in self.get_positions().items():
                    if pos.settled_quantity > 0:
                        self.sell(sym, pos.settled_quantity)
                return
            self._daily_loss_frozen = None
            self._peak_nav = pv

        # Market breadth filter
        if not self._market_ok(timestamp):
            self._go_to_cash(timestamp)
            return

        # ---- SELL: liquidate all at today's open ----
        prices = self.get_current_prices()
        for sym, pos in list(self.get_positions().items()):
            if pos.settled_quantity > 0:
                self.sell(sym, pos.settled_quantity)
                self._trades_today += 1
                if sym in self._entry_prices:
                    del self._entry_prices[sym]

        # ---- Intraday VWAP breadth: check today's market health at 14:30 ----
        date_str = timestamp.strftime("%Y%m%d")
        minute_data = self._load_minute_day(date_str)
        if not minute_data:
            return

        vwap_above = 0
        vwap_total = 0
        for code, md in minute_data.items():
            closes = md["closes"]
            volumes = md["volumes"]
            if len(closes) < 210:
                continue
            ci = 210  # 14:30
            vn = sum(closes[i] * volumes[i] for i in range(ci + 1) if volumes[i] > 0)
            vd = sum(volumes[i] for i in range(ci + 1) if volumes[i] > 0)
            if vd <= 0:
                continue
            vwap = vn / vd
            c = closes[ci]
            if c > vwap:
                vwap_above += 1
            vwap_total += 1
        intraday_breadth = vwap_above / vwap_total if vwap_total > 100 else 0.5
        if intraday_breadth < 0.35:  # Less than 35% stocks above VWAP → weak market
            self._go_to_cash(timestamp)
            return

        # ---- BUY: score stocks from minute data, buy at close ----
        universe = self.get_universe()
        if len(universe) < self.top_n:
            return

        signals = self._compute_signals(timestamp, universe, minute_data)
        if len(signals) < self.top_n:
            return

        ranked = sorted(signals, key=signals.get, reverse=True)
        selected = ranked[: self.top_n]

        # Position sizing: equal weight with cap
        w = (1.0 - self.cash_buffer) / len(selected)
        w = min(w, self.max_position_pct)

        for sym in selected:
            price = prices.get(sym)
            if price is None or price <= 0:
                continue
            target_val = pv * w
            qty = int(target_val / price / 100) * 100
            if qty <= 0:
                continue
            cost = qty * price * 1.0013
            if cost > self.get_cash():
                continue
            self.buy(sym, qty)
            self._trades_today += 1
            self._entry_prices[sym] = price

        logger.info(
            f"  {timestamp}: signals={len(signals)}, selected={len(selected)}, "
            f"trades={self._trades_today}, nav={pv:,.0f}"
        )

    # ========== Signal Computation (Defensive) ==========

    def _compute_signals(self, timestamp, universe, minute_data):
        """Defensive overnight signal: quality-first, avoid momentum chasing."""
        signals = {}
        technicals = self._compute_technicals(timestamp, universe)
        theme_strength = self._compute_theme_strength(minute_data)

        for sym in universe:
            md = None
            for suffix in ["", ".SZ", ".SH", ".BJ"]:
                code = sym + suffix if suffix else sym
                if code in minute_data:
                    md = minute_data[code]
                    break
            if md is None:
                continue

            closes = md["closes"]
            opens = md["opens"]
            volumes = md["volumes"]
            highs = md["highs"]
            lows = md["lows"]
            if len(closes) < 230:
                continue

            o = opens[0]
            c = closes[-1]
            if o <= 0 or c <= 0:
                continue

            dh = max(highs)
            dl = min(lows)
            day_range = (dh - dl) / o if o > 0 else 1

            # === Quality/Risk Filters ===
            tech = technicals.get(sym, {})
            atr = tech.get("atr", 0.03)
            vol_ratio = tech.get("vol_ratio", 1.0)

            # Skip: extreme volatility, illiquid, crashed too hard
            if atr > 0.05:
                continue  # Too volatile
            if atr < 0.005:
                continue  # Too illiquid (flat)
            if day_range > 0.10:
                continue  # Intraday range > 10% — unstable
            if vol_ratio < 0.3:
                continue  # No volume today

            # Skip: gapped down more than 5% (potential crash)
            prev_close_proxy = closes[-2] if len(closes) > 1 else o
            gap = o / prev_close_proxy - 1 if prev_close_proxy > 0 else 0
            if gap < -0.05:
                continue  # Severe gap down, too risky

            # Skip: at/near limit-down
            if c / o - 1 < -0.09:
                continue  # Near -10% limit-down

            # === Defensive Signals ===
            # 1. Theme strength (most important — sector tailwind)
            themes = self._stock_themes.get(code, [])
            theme_score = 0
            for t in themes:
                if t in theme_strength:
                    theme_score += theme_strength[t]
            theme_score = theme_score / max(len(themes), 1)

            # 2. Technical support (MA scores from daily bars)
            ma_score = tech.get("ma_score", 0)

            # 3. VWAP position (prefer stocks trading near/above VWAP)
            vwap_n = sum(closes[i] * volumes[i] for i in range(len(closes)) if volumes[i] > 0)
            vwap_d = sum(volumes[i] for i in range(len(volumes)) if volumes[i] > 0)
            vwap = vwap_n / vwap_d if vwap_d > 0 else c
            vwap_premium = (c / vwap - 1) if vwap > 0 else 0

            # 4. Gap-down recovery (contrarian: buying dips in quality stocks)
            intraday_ret = c / o - 1
            recovery_score = intraday_ret if gap < -0.01 and gap > -0.05 else 0

            # 5. Volume quality (moderate volume surge, not speculative blow-off)
            late_vol = sum(volumes[210:]) if len(volumes) > 210 else 0
            morning_vol = sum(volumes[:120])
            vol_surge = min(late_vol / (morning_vol / 4 + 1e-8), 4.0)
            vol_quality = vol_surge if 1.0 < vol_surge < 3.5 else 0  # Moderate surge, not extreme

            # 6. Price position (prefer middle-high, not extreme)
            price_pos = (c - dl) / (dh - dl + 1e-8)
            pos_score = 1.0 - abs(price_pos - 0.65) * 2  # Optimal at 65% of day range

            # 7. Reversal from low (bounced off lows = support found)
            low_dist = min(c / dl - 1, 0.05) if dl > 0 else 0

            # Combined Defensive Signal
            score = (
                0.25 * theme_score * 100  # Theme strength (25%)
                + 0.20 * ma_score  # Technical support (20%)
                + 0.15 * recovery_score * 100  # Gap recovery (15%)
                + 0.15 * pos_score  # Price position quality (15%)
                + 0.10 * np.clip(vwap_premium * 100, -2, 2)  # VWAP (10%)
                + 0.10 * vol_quality  # Volume quality (10%)
                + 0.05 * low_dist * 100  # Reversal (5%)
            )

            if score > -10:
                signals[sym] = score

        return signals

    def _compute_technicals(self, timestamp, universe):
        """Compute technical indicators from daily bars."""
        techs = {}
        for sym in universe:
            data = self._bar_cache.get(sym)
            dates = self._bar_dates.get(sym, [])
            if data is None or len(data) < 22:
                continue
            idx = self._date_index(dates, timestamp)
            if idx is None or idx < 22:
                continue
            closes = data[:idx, 0]
            highs = data[:idx, 3]
            lows = data[:idx, 4]
            volumes = data[:idx, 1]
            if len(closes) < 22:
                continue
            c = closes[-1]

            # MA5, MA10, MA20
            ma5 = np.mean(closes[-5:])
            ma10 = np.mean(closes[-10:])
            ma20 = np.mean(closes[-20:])
            # MA score: how many MAs is price above
            ma_score = (1 if c > ma5 else 0) + (1 if c > ma10 else 0) + (1 if c > ma20 else 0) - 1.5

            # Volume ratio: today vs 5-day avg
            vol_5d = np.mean(volumes[-6:-1]) if len(volumes) >= 6 else volumes[-1]
            vol_ratio = volumes[-1] / vol_5d if vol_5d > 0 else 1.0

            # ATR (20-day)
            tr = np.maximum(
                highs[-20:] - lows[-20:], np.abs(highs[-20:] - np.roll(closes, 1)[-20:])
            )
            atr = np.mean(tr[-20:]) / c if c > 0 else 0.03

            techs[sym] = {"ma_score": ma_score, "vol_ratio": vol_ratio, "atr": atr}
        return techs

    def _compute_theme_strength(self, minute_data):
        """Compute each theme's average intraday return."""
        theme_rets = defaultdict(list)
        for code, md in minute_data.items():
            if md["opens"][0] <= 0 or md["closes"][-1] <= 0:
                continue
            ret = md["closes"][-1] / md["opens"][0] - 1
            themes = self._stock_themes.get(code, [])
            for t in themes:
                theme_rets[t].append(ret)
        return {t: np.mean(rets) for t, rets in theme_rets.items() if len(rets) >= 3}

    # ========== Helpers ==========

    def _market_ok(self, timestamp):
        """Multi-layer market filter: crash days → stay cash."""
        if not self._cache_loaded:
            return True

        # 1. MA20 breadth: % of stocks above 20-day MA
        proxy = list(self._bar_cache.keys())[:80]
        if len(proxy) < 15:
            return True
        above = 0
        total = 0
        market_rets = []
        for sym in proxy:
            data = self._bar_cache.get(sym)
            dates = self._bar_dates.get(sym, [])
            if data is None or len(data) < 22:
                continue
            idx = self._date_index(dates, timestamp)
            if idx is None or idx < 22:
                continue
            c = data[idx - 1, 0]
            ma20 = np.mean(data[max(0, idx - 21) : idx, 0])
            if c > ma20:
                above += 1
            if idx >= 3 and data[idx - 2, 0] > 0:
                market_rets.append(c / data[idx - 2, 0] - 1)
            total += 1
        if total < 10:
            return True

        breadth = above / total
        if breadth < 0.50:
            return False  # Stricter: 50% threshold

        # 2. Yesterday market return: big down day → skip today
        if market_rets:
            yesterday_ret = np.mean(market_rets)
            if yesterday_ret < -0.02:
                return False

        # 3. Volatility spike: 5d vol > 1.8x 20d vol → panic, skip
        if len(market_rets) >= 20:
            vol_5d = np.std(market_rets[-5:]) if len(market_rets) >= 5 else 0
            vol_20d = np.std(market_rets[-20:]) if len(market_rets) >= 20 else 1e-8
            if vol_20d > 0 and vol_5d / vol_20d > 1.8:
                return False

        # 4. Market trend: 5d MA of market return < 0 → downtrend
        if len(market_rets) >= 5:
            ma5_ret = np.mean(market_rets[-5:])
            if ma5_ret < -0.005:
                return False

        return True

    def _go_to_cash(self, ts):
        for s, p in self.get_positions().items():
            if p.settled_quantity > 0:
                self.sell(s, p.settled_quantity)

    def _date_index(self, dates, target):
        for i in range(len(dates) - 1, -1, -1):
            if dates[i] <= target:
                return i + 1
        return None

    def _advance_days(self, d, n):
        return d + timedelta(days=n)
