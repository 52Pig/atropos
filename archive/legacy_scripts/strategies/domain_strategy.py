"""Domain Strategy — Simplified: monitors unified portfolio, rebalances per-domain."""

import logging
from datetime import date as DateType
import numpy as np
from .base import Strategy

logger = logging.getLogger(__name__)


def classify_domain(code: str) -> str:
    if code.startswith("688"):
        return "star"
    elif code.startswith("30"):
        return "chinext"
    elif code.startswith("8") or code.startswith("4"):
        return "beijing"
    return "main"


DOMAIN_CFG = {
    "main": {
        "name": "Main",
        "top_n": 8,
        "max_pos": 0.05,
        "sl": 0.05,
        "dd": 0.18,
        "rebal": 5,
        "crash": 5,
        "cap": 0.40,
    },
    "chinext": {
        "name": "ChiNext",
        "top_n": 6,
        "max_pos": 0.04,
        "sl": 0.04,
        "dd": 0.14,
        "rebal": 5,
        "crash": 5,
        "cap": 0.25,
    },
    "star": {
        "name": "STAR",
        "top_n": 5,
        "max_pos": 0.04,
        "sl": 0.03,
        "dd": 0.12,
        "rebal": 3,
        "crash": 4,
        "cap": 0.25,
    },
}


class DomainStrategy(Strategy):
    def __init__(self, dragon_scores: dict, mf_scores: dict, name="Domain"):
        super().__init__(name=name)
        self._dragon = dragon_scores
        self._mf = mf_scores
        self._dragon_snaps = sorted(dragon_scores.keys())
        self._mf_snaps = sorted(mf_scores.keys())
        self._last_rebalance = {k: None for k in DOMAIN_CFG}
        self._domain_entry = {}
        self._sold_this_bar: set[str] = set()

    def on_init(self):
        info = ", ".join(
            f"{c['name']}({c['top_n']}stk/{c['cap']:.0%})" for c in DOMAIN_CFG.values()
        )
        logger.info(
            f"Domain: {info} | Dragon snaps={len(self._dragon_snaps)} MF snaps={len(self._mf_snaps)}"
        )

    def _get_scores(self, ts: DateType):
        """Build per-domain score dicts."""
        d_date = None
        for sd in self._dragon_snaps:
            if sd <= ts:
                d_date = sd
        ds = self._dragon.get(d_date, {}) if d_date else {}

        mf_date = None
        for sd in self._mf_snaps:
            if sd <= ts:
                mf_date = sd
        mf = self._mf.get(mf_date, {}) if mf_date else {}

        result = {"main": {}, "chinext": {}, "star": {}, "_floor": {}}
        # Main + ChiNext: prefer MF, fallback Dragon for non-30xxxx
        for code, score in mf.items() if mf else ds.items():
            d = classify_domain(code)
            if d in result:
                result[d][code] = score
        # STAR + rest: Dragon
        for code, score in ds.items():
            d = classify_domain(code)
            if d in result and (d == "star" or len(result[d]) < 50):
                result[d][code] = score

        for dk in ["main", "chinext", "star"]:
            all_s = list(result[dk].values())
            result["_floor"][dk] = float(np.percentile(all_s, 40)) if all_s else 0
        return result

    def on_bar(self, ts: DateType):
        self._sold_this_bar = set()
        pv = self.get_portfolio_value()
        cash = self.get_cash()
        scores = self._get_scores(ts)
        prices = {}

        # Collect all needed codes and fetch prices
        all_codes = set()
        for dk in DOMAIN_CFG:
            dom_scores = scores.get(dk, {})
            floor = scores["_floor"].get(dk, 0)
            ranked = sorted(
                [(c, s) for c, s in dom_scores.items() if s >= floor],
                key=lambda x: x[1],
                reverse=True,
            )
            all_codes.update([c for c, _ in ranked[: DOMAIN_CFG[dk]["top_n"] * 3]])
        # Also get prices for current positions
        for sym in self.get_positions():
            all_codes.add(sym)

        if all_codes and self._data_source:
            prices = self._data_source.get_close_prices_batch(list(all_codes), ts)

        trades = 0
        for dk, cfg in DOMAIN_CFG.items():
            # Rebalance schedule
            last_rb = self._last_rebalance.get(dk)
            if last_rb and (ts - last_rb).days < cfg["rebal"]:
                continue

            dom_scores = scores.get(dk, {})
            floor = scores["_floor"].get(dk, 0)
            ranked = sorted(
                [(c, s) for c, s in dom_scores.items() if s >= floor],
                key=lambda x: x[1],
                reverse=True,
            )
            selected = [c for c, _ in ranked[: cfg["top_n"]]]
            if len(selected) < 3:
                continue

            # Check if best score too low (skip dead domains)
            best = dom_scores.get(selected[0], 0)
            if best < 0.01:
                continue

            # Sell non-selected positions in this domain
            positions = self.get_positions()
            for sym, pos in list(positions.items()):
                if classify_domain(sym) != dk:
                    continue
                if (
                    sym not in selected
                    and pos.settled_quantity > 0
                    and sym not in self._sold_this_bar
                ):
                    self.sell(sym, pos.settled_quantity)
                    self._sold_this_bar.add(sym)
                    high_key = f"_high_{dk}_{sym}"
                    if hasattr(self, high_key):
                        delattr(self, high_key)
                    trades += 1

            # Buy top-N for this domain
            domain_cap = pv * cfg["cap"]
            weight = min(cfg["max_pos"], 0.85 / max(len(selected), 1))
            lot = 100
            bought = 0
            for code in selected:
                if code in positions:
                    continue
                px = prices.get(code, 0)
                if px <= 0:
                    continue
                qty = int(weight * domain_cap / px / lot) * lot
                if qty < lot:
                    continue
                if qty * px * 1.005 > cash:
                    continue
                self.buy(code, qty)
                cash -= qty * px * 1.005
                trades += 1
                bought += 1

            self._last_rebalance[dk] = ts
            if bought > 0:
                logger.info(
                    f"  [{cfg['name']}] {bought} new, top={selected[0]}:{dom_scores.get(selected[0], 0):.3f}"
                )

        # Per-position stop loss (domain-aware)
        positions = self.get_positions()
        sl_count = 0
        for sym, pos in positions.items():
            if pos.settled_quantity <= 0:
                continue
            dk = classify_domain(sym)
            cfg = DOMAIN_CFG.get(dk)
            if not cfg:
                continue
            px = prices.get(sym, 0)
            if px <= 0:
                continue
            # Track high per stock per domain (must persist across bars to be meaningful)
            key = f"_high_{dk}_{sym}"
            high = getattr(self, key, px)
            if px > high:
                high = px
            setattr(self, key, high)
            if (px / high - 1) < -cfg["sl"] and sym not in self._sold_this_bar:
                self.sell(sym, pos.settled_quantity)
                self._sold_this_bar.add(sym)
                if hasattr(self, key):
                    delattr(self, key)
                trades += 1
                sl_count += 1

        if trades > 0:
            logger.info(f"Domain: {trades} trades (SL={sl_count})")

    def on_end(self):
        pos = len(self.get_positions())
        logger.info(f"Domain finished: {pos} positions")
