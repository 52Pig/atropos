"""Portfolio constraints for the optimizer.

Each Constraint has two methods:
- is_satisfied(weights) -> bool: check if weights satisfy the constraint
- project(weights) -> weights: project weights onto the feasible set
"""

from abc import ABC, abstractmethod
from typing import Optional


class Constraint(ABC):
    """Base class for portfolio weight constraints."""

    @abstractmethod
    def is_satisfied(self, weights: dict[str, float]) -> bool: ...

    @abstractmethod
    def project(self, weights: dict[str, float]) -> dict[str, float]: ...


class LongOnlyConstraint(Constraint):
    """Clip negative weights to zero."""

    def is_satisfied(self, weights):
        return all(w >= -1e-10 for w in weights.values())

    def project(self, weights):
        return {s: max(w, 0.0) for s, w in weights.items()}


class WeightBoundsConstraint(Constraint):
    """Per-asset floor and ceiling."""

    def __init__(self, lower: float = 0.0, upper: float = 0.10):
        self.lower = lower
        self.upper = upper

    def is_satisfied(self, weights):
        return all(self.lower - 1e-10 <= w <= self.upper + 1e-10 for w in weights.values())

    def project(self, weights):
        return {s: max(self.lower, min(self.upper, w)) for s, w in weights.items()}


class SectorExposureConstraint(Constraint):
    """Maximum total weight per sector."""

    def __init__(self, sector_map: dict[str, str], max_per_sector: float = 0.25):
        self.sector_map = sector_map
        self.max_per_sector = max_per_sector

    def is_satisfied(self, weights):
        sector_weights = self._sector_weights(weights)
        return all(w <= self.max_per_sector + 1e-10 for w in sector_weights.values())

    def _sector_weights(self, weights):
        sw = {}
        for sym, w in weights.items():
            sector = self.sector_map.get(sym, "_unknown")
            sw[sector] = sw.get(sector, 0.0) + w
        return sw

    def project(self, weights):
        sector_w = self._sector_weights(weights)
        result = {}
        for sym, w in weights.items():
            sector = self.sector_map.get(sym, "_unknown")
            sw = sector_w.get(sector, 0.0)
            if sw > self.max_per_sector and sw > 0:
                scale = self.max_per_sector / sw
                result[sym] = w * scale
            else:
                result[sym] = w
        return result


class TurnoverLimitConstraint(Constraint):
    """Limit two-way turnover relative to current weights."""

    def __init__(
        self, max_turnover: float = 0.20, current_weights: Optional[dict[str, float]] = None
    ):
        self.max_turnover = max_turnover
        self.current_weights = current_weights or {}

    def set_current_weights(self, weights: dict[str, float]) -> None:
        self.current_weights = weights

    def is_satisfied(self, weights):
        turnover = self._calc_turnover(weights)
        return turnover <= self.max_turnover + 1e-10

    def _calc_turnover(self, weights):
        all_syms = set(weights) | set(self.current_weights)
        turnover = 0.0
        for sym in all_syms:
            diff = abs(weights.get(sym, 0.0) - self.current_weights.get(sym, 0.0))
            turnover += diff
        return turnover / 2.0  # two-way

    def project(self, weights):
        turnover = self._calc_turnover(weights)
        if turnover <= self.max_turnover:
            return weights
        # Scale changes toward current weights
        scale = self.max_turnover / turnover if turnover > 0 else 1.0
        result = {}
        all_syms = set(weights) | set(self.current_weights)
        for sym in all_syms:
            target = weights.get(sym, 0.0)
            current = self.current_weights.get(sym, 0.0)
            result[sym] = current + (target - current) * scale
        return result


class MaxAssetsConstraint(Constraint):
    """Cardinality constraint: maximum number of positions."""

    def __init__(self, max_assets: int = 50):
        self.max_assets = max_assets

    def is_satisfied(self, weights):
        n = sum(1 for w in weights.values() if w > 1e-10)
        return n <= self.max_assets

    def project(self, weights):
        sorted_syms = sorted(weights, key=weights.get, reverse=True)
        result = {}
        for i, sym in enumerate(sorted_syms):
            if i < self.max_assets:
                result[sym] = weights[sym]
            else:
                result[sym] = 0.0
        return result


class FullInvestmentConstraint(Constraint):
    """Sum of weights must equal target (typically 1.0)."""

    def __init__(self, target: float = 1.0):
        self.target = target

    def is_satisfied(self, weights):
        return abs(sum(weights.values()) - self.target) < 1e-10

    def project(self, weights):
        total = sum(weights.values())
        if abs(total) < 1e-10:
            return weights
        scale = self.target / total
        return {s: w * scale for s, w in weights.items()}
