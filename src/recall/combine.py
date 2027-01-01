"""Factor combination methods.

Combine multiple factor scores into a single alpha vector using
various weighting schemes: equal-weight, IC-weighted, ICIR-weighted.
"""

from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import date as DateType
from typing import Iterable

import numpy as np


DEFAULT_MERGED_CAP = 800
FUSION_OUTPUT_CAP = 500


def normalize_recall_release(spec: dict) -> dict:
    """Translate the recall-only switch to the historical catalog schema."""
    if "recall_published" not in spec:
        return spec
    result = spec.copy()
    flag = result.pop("recall_published")
    if type(flag) is not bool:
        raise ValueError("recall_published must be boolean")
    status = "published" if flag else "exploratory"
    if result.setdefault("status", status) != status:
        raise ValueError("Conflicting recall_published and status")
    return result


def round_robin_candidates(
    candidates_by_route: dict[str, list[str]], routes: Iterable[str], budget: int
) -> list[str]:
    """Merge ranked route lists one item per route per round with stable ties."""
    if budget < 0:
        raise ValueError("budget must be non-negative")
    if budget == 0:
        return []
    ordered_routes = tuple(routes)
    selected = []
    seen = set()
    max_rank = max((len(candidates_by_route.get(route, ())) for route in ordered_routes), default=0)
    for rank in range(max_rank):
        for route in ordered_routes:
            route_candidates = candidates_by_route.get(route, ())
            if rank >= len(route_candidates):
                continue
            symbol = route_candidates[rank]
            if symbol in seen:
                continue
            seen.add(symbol)
            selected.append(symbol)
            if len(selected) == budget:
                return selected
    return selected


class FactorCombinator(ABC):
    """Abstract base for factor combination methods."""

    @abstractmethod
    def combine(
        self,
        factor_scores: dict[str, dict[str, float]],
        timestamp: DateType,
    ) -> dict[str, float]:
        """Combine per-symbol factor scores into a single alpha vector.

        Args:
            factor_scores: {symbol: {factor_name: score}}
            timestamp: current date

        Returns:
            {symbol: combined_alpha}
        """
        ...


class EqualWeight(FactorCombinator):
    """Equal-weighted combination of factor z-scores."""

    def combine(self, factor_scores, timestamp) -> dict[str, float]:
        alpha = {}
        for sym, factors in factor_scores.items():
            if factors:
                alpha[sym] = sum(factors.values()) / len(factors)
            else:
                alpha[sym] = 0.0
        return alpha


class ICWeighted(FactorCombinator):
    """Weight factors by their trailing Information Coefficient.

    IC is the correlation between factor values and forward returns.
    Requires historical factor data to compute trailing IC.
    """

    def __init__(self, trailing_days: int = 252):
        self.trailing_days = trailing_days
        self._ic_history: dict[str, list[float]] = defaultdict(list)

    def update_ic(self, factor_name: str, ic: float) -> None:
        self._ic_history[factor_name].append(ic)
        if len(self._ic_history[factor_name]) > self.trailing_days:
            self._ic_history[factor_name] = self._ic_history[factor_name][-self.trailing_days :]

    def combine(self, factor_scores, timestamp) -> dict[str, float]:
        # Compute weights from trailing mean IC
        weights = {}
        all_scores = list(factor_scores.values())
        if not all_scores:
            return {}

        factor_names = list(all_scores[0].keys())
        for name in factor_names:
            history = self._ic_history.get(name, [])
            if history:
                weights[name] = abs(np.mean(history))
            else:
                weights[name] = 1.0 / len(factor_names) if factor_names else 0.0

        total_w = sum(weights.values())
        if total_w > 0:
            for name in weights:
                weights[name] /= total_w

        alpha = {}
        for sym, factors in factor_scores.items():
            alpha[sym] = sum(
                factors.get(name, 0.0) * weights.get(name, 0.0) for name in factor_names
            )
        return alpha


class ICIRWeighted(FactorCombinator):
    """Weight factors by Information Coefficient / IC volatility (ICIR).

    ICIR = mean(IC) / std(IC) over trailing window. This penalizes
    factors with noisy IC series.
    """

    def __init__(self, trailing_days: int = 252, min_periods: int = 12):
        self.trailing_days = trailing_days
        self.min_periods = min_periods
        self._ic_history: dict[str, list[float]] = defaultdict(list)

    def update_ic(self, factor_name: str, ic: float) -> None:
        self._ic_history[factor_name].append(ic)
        if len(self._ic_history[factor_name]) > self.trailing_days:
            self._ic_history[factor_name] = self._ic_history[factor_name][-self.trailing_days :]

    def combine(self, factor_scores, timestamp) -> dict[str, float]:
        weights = {}
        all_scores = list(factor_scores.values())
        if not all_scores:
            return {}

        factor_names = list(all_scores[0].keys())
        for name in factor_names:
            history = self._ic_history.get(name, [])
            if len(history) >= self.min_periods:
                mean_ic = np.mean(history)
                std_ic = np.std(history, ddof=1)
                if std_ic > 0:
                    weights[name] = abs(mean_ic / std_ic)
                else:
                    weights[name] = abs(mean_ic)
            else:
                weights[name] = 1.0 / len(factor_names) if factor_names else 0.0

        total_w = sum(weights.values())
        if total_w > 0:
            for name in weights:
                weights[name] /= total_w

        alpha = {}
        for sym, factors in factor_scores.items():
            alpha[sym] = sum(
                factors.get(name, 0.0) * weights.get(name, 0.0) for name in factor_names
            )
        return alpha
