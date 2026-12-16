"""DragonLeaderStrategy — 龙头相似选股策略.

离线阶段：建立过去连续>=5涨停的龙头股票池，用4种embedding描述"龙头形态"。
在线阶段：每天14:45，计算全市场股票与龙头池的余弦相似度，选最相似的top N买入。

参数:
  - min_similarity: 单只龙头最低余弦相似度阈值 (默认0.6)
  - min_leader_count: 至少匹配的龙头数量 (默认3)
  - top_n: 最多买入股票数 (默认15)
  - rebalance_days: 调仓周期交易日数 (默认5)
  - cash_buffer: 现金缓冲 (默认0.10)
"""

import logging
from datetime import date as DateType
from typing import Optional

import numpy as np

from .base import Strategy

logger = logging.getLogger(__name__)


class DragonLeaderStrategy(Strategy):
    """龙头相似选股 — 余弦相似度匹配."""

    def __init__(
        self,
        dragon_pool,  # DragonLeaderPool instance
        bar_source,  # CsvDataSource for daily bars
        min_similarity: float = 0.6,
        min_leader_count: int = 3,
        top_n: int = 15,
        rebalance_days: int = 5,
        cash_buffer: float = 0.10,
        max_position_pct: float = 0.08,
        stop_loss_pct: float = 0.05,
        name: str = "DragonLeader",
    ):
        super().__init__(name=name)
        self.dragon_pool = dragon_pool
        self.bar_source = bar_source
        self.min_similarity = min_similarity
        self.min_leader_count = min_leader_count
        self.top_n = top_n
        self.rebalance_days = rebalance_days
        self.cash_buffer = cash_buffer
        self.max_position_pct = max_position_pct
        self.stop_loss_pct = stop_loss_pct

        # State
        self._last_rebalance_date: Optional[DateType] = None
        self._last_tick_date: Optional[DateType] = None
        self._trading_day_count: int = 0
        self._entry_prices: dict[str, float] = {}
        self._trades_today: int = 0

        # Cache: pre-computed query embeddings per date
        self._embedding_cache: dict[DateType, tuple[np.ndarray, list[str]]] = {}

    def on_init(self):
        if not self.dragon_pool._pool:
            loaded = self.dragon_pool.load()
            if not loaded:
                logger.warning("Dragon pool is empty! Run pool builder first.")
        logger.info(
            f"DragonLeader init: pool={len(self.dragon_pool._pool)} leaders, "
            f"min_sim={self.min_similarity}, min_leaders={self.min_leader_count}, "
            f"top_n={self.top_n}, rebalance={self.rebalance_days}d"
        )

    def on_start(self):
        self._last_rebalance_date = None
        self._last_tick_date = None
        self._trading_day_count = 0
        self._entry_prices = {}

    def on_bar(self, timestamp: DateType):
        self._sold_this_bar: set[str] = set()
        today = timestamp

        # Skip holidays
        universe = self.get_universe()
        if not universe:
            return

        # Track trading days
        new_day = self._last_tick_date != today
        if new_day:
            self._last_tick_date = today
            if self._last_rebalance_date is None:
                self._trading_day_count = self.rebalance_days
            else:
                self._trading_day_count += 1

        # Stop-loss check
        self._check_stop_loss(today)

        # Rebalance schedule
        if self._trading_day_count < self.rebalance_days:
            return

        # ---- 14:45 equivalent: screen and trade ----
        candidates = self._screen_candidates(today)
        if not candidates:
            logger.info(f"[{today}] No candidates passed similarity screen")
            return

        selected = candidates[: self.top_n]
        weight = (1.0 - self.cash_buffer) / len(selected)

        logger.info(
            f"[{today}] DragonLeader rebalance: {len(selected)} stocks, "
            f"top={selected[0][0]}:sim={selected[0][1]:.3f}"
        )

        self._rebalance(today, selected, weight)
        self._trading_day_count = 0
        self._last_rebalance_date = today

    # ========== Screening ==========

    def _screen_candidates(self, today: DateType) -> list[tuple[str, float, int]]:
        """Build embeddings for all stocks (fast: name+theme+industry only) and screen."""
        universe = self.get_universe()
        if len(universe) < 100:
            return []

        # Use fast path: skip minute data for query (name+theme+industry only)
        # Minute embedding zero-padded → cosine similarity still works
        embeddings, valid_codes = self.dragon_pool.build_query_embeddings_fast(universe)
        if len(embeddings) == 0:
            return []

        candidates = self.dragon_pool.screen_stocks(
            embeddings,
            valid_codes,
            min_similarity=self.min_similarity,
            min_leader_count=self.min_leader_count,
            top_n=self.top_n * 3,
        )
        # Note: screen_stocks calls compute_similarity which now uses
        # the full embedding by default (use_minute=False was for zero-padded queries)
        return candidates

    def _get_liquid_universe(self, universe: list[str], today: DateType) -> list[str]:
        """Filter to liquid stocks (top by recent volume/amount)."""
        # Simple: just return the universe as-is for now
        # Could filter by turnover, market cap, etc.
        return universe

    # ========== Stop Loss ==========

    def _check_stop_loss(self, today: DateType):
        positions = self.get_positions()
        if not positions:
            return
        for sym, pos in positions.items():
            quantity = (
                pos.quantity
                if hasattr(pos, "quantity")
                else pos.settled_quantity
                if hasattr(pos, "settled_quantity")
                else 0
            )
            if quantity <= 0:
                continue
            price = self._data_source.get_close_price(sym, today) if self._data_source else None
            if price is None or price <= 0:
                continue
            entry = self._entry_prices.get(sym)
            if entry is None:
                self._entry_prices[sym] = price
                continue
            ret = price / entry - 1
            if ret < -self.stop_loss_pct and sym not in self._sold_this_bar:
                self.sell(sym, quantity)
                self._sold_this_bar.add(sym)
                self._entry_prices.pop(sym, None)
                self._trades_today += 1
                logger.info(f"[{today}] STOP-LOSS {sym}: {ret:+.1%}")

    # ========== Rebalance ==========

    def _rebalance(self, today: DateType, selected: list, weight: float):
        positions = self.get_positions()
        pv = self._compute_nav(today)
        cash = self.get_cash()
        if pv <= 0:
            return

        selected_codes = set(s[0] for s in selected)
        all_syms = list(set(list(positions.keys()) + list(selected_codes)))
        prices = {}
        for sym in all_syms:
            p = self._data_source.get_close_price(sym, today) if self._data_source else None
            if p is not None and p > 0:
                prices[sym] = p

        lot = 100
        available = max(0, cash - pv * self.cash_buffer)
        self._trades_today = 0

        # Sell removed
        for sym, pos in list(positions.items()):
            quantity = (
                pos.quantity
                if hasattr(pos, "quantity")
                else pos.settled_quantity
                if hasattr(pos, "settled_quantity")
                else 0
            )
            if sym not in selected_codes and quantity > 0 and sym not in self._sold_this_bar:
                price = prices.get(sym)
                if price is None:
                    continue
                self.sell(sym, quantity)
                self._sold_this_bar.add(sym)
                self._entry_prices.pop(sym, None)
                available += quantity * price * 0.995
                self._trades_today += 1

        # Buy selected
        for sym, sim, lc in selected:
            price = prices.get(sym)
            if price is None:
                continue
            pos = positions.get(sym)
            cur_qty = (
                pos.quantity
                if pos and hasattr(pos, "quantity")
                else pos.settled_quantity
                if pos and hasattr(pos, "settled_quantity")
                else 0
            )
            if cur_qty is None:
                cur_qty = 0

            target_value = weight * pv
            current_value = cur_qty * price
            delta_value = target_value - current_value
            if abs(delta_value) < price * lot * 2:
                continue
            delta_qty = int(delta_value / price)
            delta_qty = (delta_qty // lot) * lot
            if delta_qty > 0:
                max_qty = int(pv * self.max_position_pct / price)
                max_qty = (max_qty // lot) * lot
                delta_qty = min(delta_qty, max_qty - cur_qty)
                if delta_qty <= 0:
                    continue
                cost = delta_qty * price * 1.005
                if cost <= available:
                    self.buy(sym, delta_qty)
                    self._entry_prices[sym] = price
                    available -= cost
                    self._trades_today += 1
            elif delta_qty < 0:
                sell_qty = min(-delta_qty, cur_qty)
                sell_qty = (sell_qty // lot) * lot
                if sell_qty > 0:
                    self.sell(sym, sell_qty)
                    self._trades_today += 1

    def _compute_nav(self, today: DateType) -> float:
        cash = self.get_cash()
        positions = self.get_positions()
        nav = cash
        for sym, pos in positions.items():
            quantity = (
                pos.quantity
                if hasattr(pos, "quantity")
                else pos.settled_quantity
                if hasattr(pos, "settled_quantity")
                else 0
            )
            if quantity > 0:
                price = self._data_source.get_close_price(sym, today) if self._data_source else None
                if price and price > 0:
                    nav += quantity * price
        return nav

    def on_end(self):
        logger.info(f"DragonLeader finished. Final positions: {len(self.get_positions())}")
