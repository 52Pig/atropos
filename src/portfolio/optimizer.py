"""Portfolio optimizers: convert alpha vector to target weights.

Implementations range from simple ranking-based (EqualWeight, AlphaProportional)
to full mean-variance optimization using coordinate descent (no solver dependency).
"""

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from .constraints import Constraint


class PortfolioOptimizer(ABC):
    """Converts an alpha vector into target portfolio weights."""

    @abstractmethod
    def optimize(
        self,
        alpha: dict[str, float],
        prices: dict[str, float],
        current_weights: dict[str, float],
        constraints: Optional[list[Constraint]] = None,
        covariance: Optional[np.ndarray] = None,
        symbol_index: Optional[dict[str, int]] = None,
    ) -> dict[str, float]:
        """Compute target weights.

        Returns:
            dict[symbol] -> target weight (should sum to ~1.0).
            Symbols not present are interpreted as weight 0.
        """
        ...

    def _apply_constraints(
        self,
        weights: dict[str, float],
        constraints: Optional[list[Constraint]],
    ) -> dict[str, float]:
        if constraints is None:
            return weights
        for c in constraints:
            weights = c.project(weights)
        # Final normalization
        total = sum(weights.values())
        if total > 0:
            weights = {s: w / total for s, w in weights.items()}
        return weights


class EqualWeightOptimizer(PortfolioOptimizer):
    """1/N across the top N symbols by alpha rank."""

    def __init__(self, top_n: int = 50):
        self.top_n = top_n

    def optimize(self, alpha, prices, current_weights, constraints=None, **kwargs):
        # Rank by alpha
        ranked = sorted(alpha, key=alpha.get, reverse=True)
        top_symbols = ranked[: self.top_n]

        weight = 1.0 / len(top_symbols) if top_symbols else 0.0
        weights = {s: weight for s in top_symbols}

        return self._apply_constraints(weights, constraints)


class AlphaProportionalOptimizer(PortfolioOptimizer):
    """Weight proportional to alpha, only for positive-alpha symbols."""

    def __init__(self, top_n: int = 100):
        self.top_n = top_n

    def optimize(self, alpha, prices, current_weights, constraints=None, **kwargs):
        # Select symbols with positive alpha
        positive = {s: a for s, a in alpha.items() if a > 0}
        # Take top N
        ranked = sorted(positive, key=positive.get, reverse=True)[: self.top_n]

        total_alpha = sum(positive.get(s, 0) for s in ranked)
        if total_alpha <= 0:
            return {}

        weights = {s: positive[s] / total_alpha for s in ranked}
        return self._apply_constraints(weights, constraints)


class MeanVarianceOptimizer(PortfolioOptimizer):
    """Mean-variance optimization with constraints.

    Maximize: w^T @ alpha - risk_aversion * w^T @ Sigma @ w
    Subject to constraints.

    Uses coordinate descent for the unconstrained inner problem,
    then applies constraint projections iteratively. No solver dependency.
    """

    def __init__(
        self,
        risk_aversion: float = 1.0,
        max_iter: int = 500,
        tol: float = 1e-6,
    ):
        self.risk_aversion = risk_aversion
        self.max_iter = max_iter
        self.tol = tol

    def optimize(
        self,
        alpha,
        prices,
        current_weights,
        constraints=None,
        covariance=None,
        symbol_index=None,
    ):
        syms = list(alpha.keys())
        if not syms:
            return {}

        N = len(syms)
        alpha_vec = np.array([alpha.get(s, 0.0) for s in syms])

        # If no covariance, use identity (simplifies to alpha-weighted)
        if covariance is None:
            # Diagonal covariance proxy from prices
            cov = np.eye(N) * 0.01  # placeholder
        else:
            cov = covariance

        # Initial weights: current or equal
        w = np.zeros(N)
        for i, s in enumerate(syms):
            w[i] = current_weights.get(s, 0.0)
        if np.sum(w) < 1e-10:
            w = np.ones(N) / N

        # Coordinate descent
        for _ in range(self.max_iter):
            w_old = w.copy()

            for i in range(N):
                # Unconstrained update for weight i:
                # max_{w_i} w_i * alpha_i - gamma * (w_i^2 * Sigma_ii + 2 * w_i * sum_{j!=i} w_j * Sigma_ij)
                # derivative: alpha_i - gamma * (2 * w_i * Sigma_ii + 2 * sum_{j!=i} w_j * Sigma_ij) = 0
                # -> w_i = (alpha_i / (2 * gamma) - sum_{j!=i} w_j * Sigma_ij) / Sigma_ii
                if cov[i, i] > 1e-10:
                    cross_term = np.dot(cov[i, :], w) - cov[i, i] * w[i]
                    w[i] = (alpha_vec[i] / (2 * self.risk_aversion) - cross_term) / cov[i, i]
                else:
                    w[i] = alpha_vec[i] / (2 * self.risk_aversion)

            # Clip negative (long-only by default)
            w = np.clip(w, 0, None)

            # Normalize
            total = np.sum(w)
            if total > 0:
                w = w / total

            if np.max(np.abs(w - w_old)) < self.tol:
                break

        weights = {syms[i]: float(w[i]) for i in range(N) if w[i] > 1e-10}
        return self._apply_constraints(weights, constraints)
