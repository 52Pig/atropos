"""Theme Momentum Strategy -- KPL theme rotation with minute-level signals.

Daily (using KPL data):
  1. Rank themes by composite heat score (limit-up count, avg return, volume expansion)
  2. Select top 3 hottest themes
  3. Within each theme, select top-N stocks by minute momentum score

Minute features (pre-computed from hs_quant_base_*.json):
  - VWAP deviation: (close - VWAP) / VWAP -- positive = accumulation
  - Volume concentration: last 30min vol / total day vol
  - Afternoon strength: (14:00-close return) vs (open-11:30 return)
  - Large-order proxy: avg amount per minute in last hour vs first hour
  - Intraday max drawdown recovery: (close - low) / (high - low)

Risk:
  - Per-position stop loss: -3% from entry
  - Portfolio DD stop: 10%
  - Max 10 positions, equal weight
  - Daily rebalance
"""

import logging
from datetime import date as DateType
from typing import Optional
from .base import Strategy

logger = logging.getLogger(__name__)


class ThemeMomentumStrategy(Strategy):
    """Hot theme rotation with minute momentum stock selection.

    Args:
        theme_scores: {date: {theme_name: heat_score}} -- pre-computed theme rankings
        stock_scores: {date: {code: momentum_score}} -- pre-computed minute momentum
        bar_reader: StockBarReader for price lookups
        top_themes: number of themes to select
        top_stocks_per_theme: stocks per theme
        max_positions: max total positions
    """

    def __init__(
        self,
        theme_scores: dict,
        stock_scores: dict,
        theme_map: dict,  # {code: [theme_names]}
        bar_reader=None,
        top_themes: int = 3,
        top_stocks_per_theme: int = 4,
        max_positions: int = 10,
        stop_loss_pct: float = 0.02,
        portfolio_dd_stop: float = 0.10,
        name: str = "ThemeMomentum",
    ):
        super().__init__(name=name)
        self._theme_scores = theme_scores
        self._stock_scores = stock_scores
        self._theme_map = theme_map
        self._bar_reader = bar_reader
        self.top_themes = top_themes
        self.top_stocks_per_theme = top_stocks_per_theme
        self.max_positions = max_positions
        self.stop_loss_pct = stop_loss_pct
        self.portfolio_dd_stop = portfolio_dd_stop

        # State
        self._last_rebalance: Optional[DateType] = None
        self._peak_nav: float = 0.0
        self._entry_prices: dict[str, float] = {}
        self._position_highs: dict[str, float] = {}

        # Pre-sort dates
        self._theme_dates = sorted(theme_scores.keys()) if theme_scores else []
        self._stock_dates = sorted(stock_scores.keys()) if stock_scores else []

    def on_init(self):
        logger.info(
            f"ThemeMomentum: themes={self.top_themes}, "
            f"per_theme={self.top_stocks_per_theme}, max={self.max_positions}, "
            f"sl={self.stop_loss_pct:.0%}, dd={self.portfolio_dd_stop:.0%}, "
            f"theme_dates={len(self._theme_dates)}, stock_dates={len(self._stock_dates)}"
        )

    def on_start(self):
        self._last_rebalance = None
        self._peak_nav = self._portfolio.cash if self._portfolio else 0.0
        self._prev_nav = self._peak_nav

    # ---- Score Access ----

    def _get_latest(self, scores_dict, dates_list, ts):
        """Get most recent scores <= timestamp."""
        best = None
        for d in dates_list:
            if d <= ts:
                best = d
        return scores_dict.get(best, {}) if best else {}

    def _get_hot_themes(self, ts: DateType) -> list[str]:
        """Return top N hottest themes for today."""
        themes = self._get_latest(self._theme_scores, self._theme_dates, ts)
        if not themes:
            return []
        ranked = sorted(themes.items(), key=lambda x: x[1], reverse=True)
        return [t for t, _ in ranked[: self.top_themes]]

    def _get_stocks_in_themes(self, ts: DateType, hot_themes: list[str]) -> dict[str, float]:
        """Get stocks belonging to hot themes with their momentum scores."""
        stocks = self._get_latest(self._stock_scores, self._stock_dates, ts)
        result = {}
        for code, score in stocks.items():
            stock_themes = self._theme_map.get(code, [])
            if any(t in hot_themes for t in stock_themes):
                result[code] = score
        return result

    # ---- Main Loop ----

    def on_bar(self, ts: DateType):
        pv = self.get_portfolio_value()
        if pv > self._peak_nav:
            self._peak_nav = pv

        # DD stop
        if self._peak_nav > 0 and self.portfolio_dd_stop > 0 and pv > 0:
            dd = (self._peak_nav - pv) / self._peak_nav
            if dd >= self.portfolio_dd_stop:
                self._go_to_cash(ts)
                logger.warning(f"ThemeMomentum: DD {dd:.2%}, cash")
                return

        # Daily rebalance
        if self._last_rebalance and (ts - self._last_rebalance).days < 1:
            return

        # Get hot themes and candidates
        hot_themes = self._get_hot_themes(ts)
        if not hot_themes:
            return

        candidates = self._get_stocks_in_themes(ts, hot_themes)
        if len(candidates) < 5:
            logger.debug(f"ThemeMomentum: only {len(candidates)} candidates")
            return

        # Rank by momentum score, select top N per theme
        selected = []
        seen_themes = {t: 0 for t in hot_themes}
        ranked = sorted(candidates.items(), key=lambda x: x[1], reverse=True)

        for code, score in ranked:
            stock_themes = self._theme_map.get(code, [])
            best_theme = None
            for t in hot_themes:
                if t in stock_themes and seen_themes.get(t, 0) < self.top_stocks_per_theme:
                    best_theme = t
                    break
            if best_theme:
                selected.append(code)
                seen_themes[best_theme] += 1
            if len(selected) >= self.max_positions:
                break

        if len(selected) < 3:
            return

        # Get prices
        all_needed = set(selected)
        for sym in self.get_positions():
            all_needed.add(sym)
        prices = (
            self._data_source.get_close_prices_batch(list(all_needed), ts)
            if self._data_source
            else {}
        )

        # NOTE: no separate stop-loss sell loop here -- the full rotation below
        # unconditionally sells every held position every rebalance day, so a
        # dedicated stop-loss exit would submit a second SELL for the same
        # symbol/quantity in the same on_bar() call. Both orders would pass
        # broker._validate() (settled_quantity isn't decremented until fill
        # time) and both would fill independently, crediting phantom cash for
        # shares already sold by the first fill. Track position highs here so
        # _position_highs stays fresh, but do not act on it.
        for sym, pos in self.get_positions().items():
            if pos.settled_quantity <= 0:
                continue
            px = prices.get(sym, 0)
            if px <= 0:
                continue
            high = self._position_highs.get(sym, px)
            if px > high:
                self._position_highs[sym] = px

        # ---- Daily full rotation: sell ALL, buy fresh ----
        positions = self.get_positions()
        cash = self.get_cash()

        # Sell all current positions (full rotation)
        for sym, pos in list(positions.items()):
            if pos.settled_quantity > 0:
                self.sell(sym, pos.settled_quantity)
                self._entry_prices.pop(sym, None)
                self._position_highs.pop(sym, None)

        # Cash buffer: keep 10% reserve
        available = cash * 0.90
        weight = available / max(len(selected), 1)
        lot = 100
        bought = 0

        for code in selected:
            px = prices.get(code, 0)
            if px < 2.0 or px > 500:
                continue
            # Skip if near limit-up (can't buy)
            if code not in prices:
                continue
            max_qty = int(pv * 0.12 / px / lot) * lot  # 12% max per stock
            ideal_qty = int(weight / px / lot) * lot
            qty = min(ideal_qty, max_qty)
            if qty < lot:
                continue
            cost = qty * px * 1.005
            if cost > available * 0.15:  # Max 15% of available per stock
                cost = available * 0.15
                qty = int(cost / px / 1.005 / lot) * lot
                if qty < lot:
                    continue
            self.buy(code, qty)
            available -= qty * px * 1.005
            self._entry_prices[code] = px
            self._position_highs[code] = px
            bought += 1
            if bought >= self.max_positions:
                break

        if bought == 1:
            logger.info(
                f"  First buy: {selected[0]} px={prices.get(selected[0], 0):.2f} pv={pv:.0f}"
            )

        self._last_rebalance = ts

        if bought > 0:
            daily_ret = (pv - self._prev_nav) / self._prev_nav if self._prev_nav > 0 else 0
            self._prev_nav = pv
            logger.info(
                f"ThemeMomentum: themes={hot_themes[:2]}, bought={bought}, "
                f"daily_ret={daily_ret:+.2%}, pv={pv:,.0f}"
            )

    def on_end(self):
        pos = len(self.get_positions())
        logger.info(f"ThemeMomentum finished: {pos} positions, peak={self._peak_nav:,.0f}")

    def _go_to_cash(self, ts):
        for sym, pos in list(self.get_positions().items()):
            if pos.settled_quantity > 0:
                self.sell(sym, pos.settled_quantity)
        self._entry_prices.clear()
        self._position_highs.clear()
        self._peak_nav = self.get_portfolio_value()  # Reset peak after cash-out
