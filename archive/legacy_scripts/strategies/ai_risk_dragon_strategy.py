"""AIRiskDragonStrategy — AIRiskV1 + Dragon Leader negative filter.

Uses the working AIRiskV1 composite_score ranking, but only selects stocks
that pass a dragon leader similarity filter (must look somewhat like past
dragon leaders). This eliminates stocks that have no "dragon potential".

Parameters (in addition to AIRiskV1's):
  - dragon_min_similarity: minimum cosine sim to pass filter (default 0.4)
  - dragon_min_leaders: minimum matching leaders (default 1)
"""

import logging
from datetime import date as DateType, timedelta


from .ai_risk_strategy import AIRiskStrategy

logger = logging.getLogger(__name__)


class AIRiskDragonStrategy(AIRiskStrategy):
    """AIRiskV1 + Dragon Leader filter — best of both worlds."""

    def __init__(
        self,
        prediction_source,
        dragon_pool,  # DragonLeaderPool instance
        top_n: int = 15,
        rebalance_days: int = 5,
        max_position_pct: float = 0.08,
        cash_buffer: float = 0.10,
        stop_loss_pct: float = 0.05,
        take_profit_pct: float = 0.08,
        dd_stop_pct: float = 0.15,
        dd_freeze_days: int = 10,
        market_breadth_threshold: float = 0.45,
        market_proxy_n: int = 30,
        dragon_min_similarity: float = 0.4,
        dragon_min_leaders: int = 1,
        name: str = "AIRiskDragon",
    ):
        # Call AIRiskStrategy's init
        super().__init__(
            prediction_source=prediction_source,
            top_n=top_n,
            rebalance_days=rebalance_days,
            max_position_pct=max_position_pct,
            cash_buffer=cash_buffer,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
            dd_stop_pct=dd_stop_pct,
            dd_freeze_days=dd_freeze_days,
            market_breadth_threshold=market_breadth_threshold,
            market_proxy_n=market_proxy_n,
            name=name,
        )
        self.dragon_pool = dragon_pool
        self.dragon_min_similarity = dragon_min_similarity
        self.dragon_min_leaders = dragon_min_leaders

    def on_init(self):
        super().on_init()
        if not self.dragon_pool._pool:
            self.dragon_pool.load()
        # Pre-load all embedding data
        self.dragon_pool._load_name_embeddings()
        self.dragon_pool._load_theme_data()
        self.dragon_pool._load_theme_embeddings()
        self.dragon_pool._load_industry_data()
        self.dragon_pool._load_minute_cache()
        logger.info(
            f"AIRiskDragon init: dragon_pool={len(self.dragon_pool._pool)} leaders, "
            f"min_sim={self.dragon_min_similarity}, min_leaders={self.dragon_min_leaders}"
        )

    def _apply_dragon_filter(self, universe: list[str]) -> list[str]:
        """Filter universe: only keep stocks with dragon leader similarity."""
        if not universe:
            return []

        # Build fast query embeddings and compute similarity
        embeddings, valid_codes = self.dragon_pool.build_query_embeddings_fast(universe)
        if len(embeddings) == 0:
            return []

        sim_matrix = self.dragon_pool.compute_similarity(embeddings, use_minute=True)

        # Filter by similarity threshold
        passed = []
        for i, code in enumerate(valid_codes):
            row = sim_matrix[i]
            high_sim = (row > self.dragon_min_similarity).sum()
            if high_sim >= self.dragon_min_leaders:
                passed.append(code)

        return passed

    def on_bar(self, timestamp: DateType):
        """Override: filter universe by dragon similarity before ranking."""
        self._sold_this_bar: set[str] = set()
        today = timestamp

        # Skip holidays
        universe = self.get_universe()
        if not universe:
            return

        # Track trading day transitions
        new_trading_day = self._last_tick_date != today
        if new_trading_day:
            self._last_tick_date = today
            if self._last_rebalance_date is None:
                self._trading_day_count = self.rebalance_days
            else:
                self._trading_day_count += 1

        # DD check (same as AIRiskV1)
        yesterday = self._clock.peek_prev() if self._clock else None
        decision_date = yesterday if yesterday else today
        pv = self._compute_current_nav(decision_date)
        if pv > self._peak_nav:
            self._peak_nav = pv

        if self._peak_nav > 0 and self.dd_stop_pct > 0:
            current_dd = (self._peak_nav - pv) / self._peak_nav
            if current_dd >= self.dd_stop_pct:
                if self._dd_frozen_until is None:
                    self._dd_frozen_until = today + timedelta(days=self.dd_freeze_days)
                    self._liquidate_all(today)
                    logger.warning(f"[{today}] DD STOP: {current_dd:.2%}")
                return

        if self._dd_frozen_until is not None:
            if today < self._dd_frozen_until:
                return
            self._dd_frozen_until = None
            self._peak_nav = pv

        # Stop-loss check
        self._check_stop_loss_take_profit(decision_date)

        # Rebalance schedule
        if self._trading_day_count < self.rebalance_days:
            return

        # Market timing
        if not self._market_healthy(today):
            self._liquidate_all(today)
            self._trading_day_count = 0
            self._last_rebalance_date = today
            return

        # Get predictions
        pred_date = self._get_prev_trading_day(today)
        if pred_date is None:
            return
        day_preds = self._predictions.get(pred_date, {})
        if not day_preds:
            return

        # === DRAGON FILTER: narrow universe to dragon-like stocks ===
        filtered_universe = self._apply_dragon_filter(universe)
        if len(filtered_universe) < self.top_n:
            logger.info(
                f"[{today}] Dragon filter too strict: {len(filtered_universe)}/{len(universe)} passed"
            )
            # Fall back to full universe if too few pass
            filtered_universe = universe

        # Score and rank (same as AIRiskV1, but on filtered universe)
        scored = {}
        for bar_sym in filtered_universe:
            ps = self._bar_to_pred.get(bar_sym)
            if ps and ps in day_preds:
                scored[bar_sym] = day_preds[ps]

        if not scored:
            return

        ranked = sorted(scored.items(), key=lambda x: x[1], reverse=True)
        selected = [code for code, _ in ranked[: self.top_n]]
        weight = (1.0 - self.cash_buffer) / len(selected)

        logger.info(
            f"[{today}] AIRiskDragon: {len(selected)} stocks "
            f"(from {len(filtered_universe)} dragon-filtered)"
        )

        self._rebalance(decision_date, selected, weight)
        self._trading_day_count = 0
        self._last_rebalance_date = today
