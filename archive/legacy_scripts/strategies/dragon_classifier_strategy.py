"""DragonClassifierStrategy — standalone dragon leader prediction model.

Uses a trained GradientBoosting classifier on 224-dim embeddings to predict
which stocks will become dragon leaders. No dependency on AIRiskV1 or
composite_score.

Training: train_dragon_classifier.py
Model: D:/tool/dataset/strategy_data/dragon_classifier.pkl
"""

import logging
import pickle
import os
from datetime import date as DateType
import numpy as np
from .base import Strategy

logger = logging.getLogger(__name__)


class DragonClassifierStrategy(Strategy):
    def __init__(
        self,
        model_path: str = r"D:\tool\dataset\strategy_data\dragon_classifier.pkl",
        top_n: int = 15,
        rebalance_days: int = 5,
        cash_buffer: float = 0.10,
        max_position_pct: float = 0.08,
        stop_loss_pct: float = 0.05,
        min_probability: float = 0.4,
        name: str = "DragonCLF",
    ):
        super().__init__(name=name)
        self.model_path = model_path
        self.top_n = top_n
        self.rebalance_days = rebalance_days
        self.cash_buffer = cash_buffer
        self.max_position_pct = max_position_pct
        self.stop_loss_pct = stop_loss_pct
        self.min_probability = min_probability

        self._model = None
        self._last_rebalance_date = None
        self._last_tick_date = None
        self._trading_day_count = 0
        self._entry_prices = {}

        # Lazy-loaded embeddings
        self._names = None
        self._themes = None
        self._theme_map = None
        self._industries = None
        self._minute_cache = None

    def on_init(self):
        with open(self.model_path, "rb") as f:
            self._model = pickle.load(f)
        self._load_embeddings()
        logger.info(f"DragonCLF init: top_n={self.top_n}, rebalance={self.rebalance_days}d")

    def _load_embeddings(self):
        import json
        import csv
        from collections import defaultdict

        if self._names:
            return
        with open(r"D:\tool\dataset\source_data\name_emb_v2.json", encoding="utf-8") as f:
            self._names = json.load(f)
        with open(r"D:\tool\dataset\source_data\theme_emb_v2.json", encoding="utf-8") as f:
            self._themes = json.load(f)
        with open(r"D:\tool\dataset\strategy_data\sw_industry.json", encoding="utf-8") as f:
            self._industries = json.load(f)
        self._theme_map = defaultdict(list)
        with open(r"D:\tool\dataset\kpl_all_sector_stocks_details.csv", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                c, t = row.get("股票代码", "").strip(), row.get("题材名称", "").strip()
                if c and t:
                    self._theme_map[c].append(t)
        with open(r"D:\tool\dataset\strategy_data\minute_emb_cache.json", encoding="utf-8") as f:
            self._minute_cache = json.load(f)
        logger.info(
            f"Loaded emb data: names={len(self._names)} themes={len(self._themes)} ind={len(self._industries)} min={len(self._minute_cache)}"
        )

    def _build_emb(self, code):
        clean = code.replace(".SH", "").replace(".SZ", "").replace(".BJ", "")
        # Minute (64d)
        min_emb = np.array(
            self._minute_cache.get(clean, self._minute_cache.get(code, [0] * 64)), dtype=np.float32
        )
        if len(min_emb) != 64:
            min_emb = np.zeros(64, dtype=np.float32)
        # Name (64d)
        name_emb = np.zeros(64, dtype=np.float32)
        for k in [code, clean, code + ".SH", code + ".SZ"]:
            v = self._names.get(k, {})
            e = v.get("emb", []) if isinstance(v, dict) else v
            if len(e) == 64:
                name_emb = np.array(e, dtype=np.float32)
                break
        # Theme (64d)
        tlist = self._theme_map.get(clean, [])
        tembs = [
            np.array(self._themes[t], dtype=np.float32)
            for t in tlist
            if t in self._themes and len(self._themes[t]) == 64
        ]
        theme_emb = np.mean(tembs, axis=0) if tembs else np.zeros(64, dtype=np.float32)
        # Industry (32d)
        ind = self._industries.get(clean, self._industries.get(code, ""))
        if ind:
            seed = hash(ind) % (2**31)
            rng = np.random.RandomState(seed)
            ind_emb = rng.randn(32).astype(np.float32)
            ind_emb /= np.linalg.norm(ind_emb) + 1e-10
        else:
            ind_emb = np.zeros(32, dtype=np.float32)
        return np.concatenate([min_emb, name_emb, theme_emb, ind_emb])

    def on_start(self):
        self._last_rebalance_date = None
        self._last_tick_date = None
        self._trading_day_count = 0
        self._entry_prices = {}

    def on_bar(self, timestamp: DateType):
        self._sold_this_bar: set[str] = set()
        today = timestamp
        universe = self.get_universe()
        if not universe:
            return

        new_day = self._last_tick_date != today
        if new_day:
            self._last_tick_date = today
            self._last_rebalance_date = self._last_rebalance_date or today
            self._trading_day_count += 1

        # Stop-loss
        self._check_stop_loss(today)

        if self._trading_day_count < self.rebalance_days:
            return

        # Score all stocks with classifier
        scored = self._score_stocks(universe)
        if not scored:
            return

        ranked = sorted(scored.items(), key=lambda x: x[1], reverse=True)
        selected = [c for c, s in ranked[: self.top_n] if s >= self.min_probability]
        if len(selected) < 3:
            selected = [c for c, _ in ranked[: self.top_n]]

        weight = (1.0 - self.cash_buffer) / len(selected)
        logger.info(
            f"[{today}] DragonCLF: {len(selected)} stocks, top={selected[0]}:{scored[selected[0]]:.3f}"
        )

        self._rebalance(today, selected, weight)
        self._trading_day_count = 0
        self._last_rebalance_date = today

    def _score_stocks(self, universe):
        # Use pre-computed embeddings (16MB JSON, loaded once)
        if not hasattr(self, "_all_embs"):
            emb_path = r"D:\tool\dataset\strategy_data\all_stock_embs_224d.json"
            if os.path.exists(emb_path):
                import json

                with open(emb_path, "r", encoding="utf-8") as f:
                    self._all_embs = json.load(f)
                logger.info(f"Loaded {len(self._all_embs)} pre-computed embeddings")
            else:
                self._all_embs = {}

        X = []
        valid = []
        for c in universe:
            clean = c.replace(".SH", "").replace(".SZ", "").replace(".BJ", "")
            emb = self._all_embs.get(clean, self._all_embs.get(c))
            if emb is not None:
                X.append(emb)
                valid.append(c)
        if not X:
            return {}
        X = np.array(X, dtype=np.float32)
        probs = self._model.predict_proba(X)[:, 1]
        return {c: float(p) for c, p in zip(valid, probs)}

    def _check_stop_loss(self, today):
        for sym, pos in self.get_positions().items():
            qty = (
                pos.quantity
                if hasattr(pos, "quantity")
                else (pos.settled_quantity if hasattr(pos, "settled_quantity") else 0)
            )
            if qty <= 0:
                continue
            px = self._data_source.get_close_price(sym, today) if self._data_source else None
            if px is None or px <= 0:
                continue
            entry = self._entry_prices.get(sym)
            if entry is None:
                self._entry_prices[sym] = px
                continue
            if px / entry - 1 < -self.stop_loss_pct and sym not in self._sold_this_bar:
                self.sell(sym, qty)
                self._sold_this_bar.add(sym)
                self._entry_prices.pop(sym, None)

    def _rebalance(self, today, selected, weight):
        positions = self.get_positions()
        pv = self._compute_nav(today)
        cash = self.get_cash()
        if pv <= 0:
            return
        sel_set = set(selected)
        prices = {}
        for s in set(list(positions.keys()) + selected):
            p = self._data_source.get_close_price(s, today) if self._data_source else None
            if p and p > 0:
                prices[s] = p
        lot, avail = 100, max(0, cash - pv * self.cash_buffer)
        for sym, pos in list(positions.items()):
            qty = (
                pos.quantity
                if hasattr(pos, "quantity")
                else (pos.settled_quantity if hasattr(pos, "settled_quantity") else 0)
            )
            if sym not in sel_set and qty > 0 and sym not in self._sold_this_bar:
                px = prices.get(sym)
                if px:
                    self.sell(sym, qty)
                    self._sold_this_bar.add(sym)
                    self._entry_prices.pop(sym, None)
                    avail += qty * px * 0.995
        for sym in selected:
            px = prices.get(sym)
            if not px:
                continue
            pos = positions.get(sym)
            cq = (
                pos.quantity
                if pos and hasattr(pos, "quantity")
                else (pos.settled_quantity if pos and hasattr(pos, "settled_quantity") else 0) or 0
            )
            tv = weight * pv
            dv = tv - cq * px
            if abs(dv) < px * lot * 2:
                continue
            dq = int(dv / px) // lot * lot
            if dq > 0:
                mq = int(pv * self.max_position_pct / px) // lot * lot
                dq = min(dq, mq - cq)
                if dq > 0 and dq * px * 1.005 <= avail:
                    self.buy(sym, dq)
                    self._entry_prices[sym] = px
                    avail -= dq * px * 1.005
            elif dq < 0 and sym not in self._sold_this_bar:
                sq = min(-dq, cq) // lot * lot
                if sq > 0:
                    self.sell(sym, sq)
                    self._sold_this_bar.add(sym)

    def _compute_nav(self, today):
        nav = self.get_cash()
        for sym, pos in self.get_positions().items():
            qty = (
                pos.quantity
                if hasattr(pos, "quantity")
                else (pos.settled_quantity if hasattr(pos, "settled_quantity") else 0)
            )
            if qty > 0:
                px = self._data_source.get_close_price(sym, today) if self._data_source else None
                if px and px > 0:
                    nav += qty * px
        return nav
