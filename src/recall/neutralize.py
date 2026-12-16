"""Alpha neutralization: remove unwanted exposures from the combined alpha vector.

Common neutralizations:
- Sector: demean alpha within each sector to remove sector bets
- Size: regress alpha on log market cap and take residual
- Orthogonalization: Gram-Schmidt against risk factor exposures
"""

from datetime import date as DateType
from typing import Optional

import numpy as np


def sector_neutralize(
    alpha: dict[str, float],
    universe: list[str],
    date: DateType,
    data_source,
) -> dict[str, float]:
    """Demean alpha within each sector.

    Removes sector-level bets so alpha captures only stock-specific skill.
    """
    if not alpha:
        return alpha

    # Group symbols by sector
    sectors: dict[str, list[str]] = {}
    for sym in universe:
        sector = data_source.get_sector(sym, date)
        if not sector:
            sector = "_unknown"
        if sector not in sectors:
            sectors[sector] = []
        sectors[sector].append(sym)

    result = {}
    for sector, symbols in sectors.items():
        sector_alphas = [alpha.get(s, 0.0) for s in symbols]
        if sector_alphas:
            mean_alpha = float(np.mean(sector_alphas))
            for s in symbols:
                result[s] = alpha.get(s, 0.0) - mean_alpha

    return result


def size_neutralize(
    alpha: dict[str, float],
    universe: list[str],
    date: DateType,
    data_source,
) -> dict[str, float]:
    """Regress alpha on log market cap and return residuals.

    Removes the size effect from the alpha signal.
    """
    if not alpha:
        return alpha

    fundamentals = data_source.get_fundamentals(universe, date, ["market_cap"])
    import math

    valid_syms = []
    x_vals = []
    y_vals = []

    for sym in universe:
        mcap = fundamentals.get(sym, {}).get("market_cap", 0)
        if mcap > 0 and sym in alpha:
            valid_syms.append(sym)
            x_vals.append(math.log(mcap))
            y_vals.append(alpha[sym])

    if len(valid_syms) < 3:
        return alpha

    X = np.array(x_vals)
    Y = np.array(y_vals)

    # OLS: Y ~ X
    X_design = np.column_stack([np.ones(len(X)), X])
    try:
        coeffs = np.linalg.lstsq(X_design, Y, rcond=None)[0]
        residuals = Y - X_design @ coeffs
        return {valid_syms[i]: float(residuals[i]) for i in range(len(valid_syms))}
    except np.linalg.LinAlgError:
        return alpha


class FactorNeutralizer:
    """Orthogonalize alpha against a set of risk factor exposures.

    Uses Gram-Schmidt orthogonalization: alpha_residual = alpha - sum(proj(alpha, risk_i)).
    """

    def __init__(self, risk_factor_names: Optional[list[str]] = None):
        self.risk_factor_names = risk_factor_names or []

    def neutralize(
        self,
        alpha: dict[str, float],
        universe: list[str],
        date: DateType,
        data_source,
        risk_exposures: Optional[np.ndarray] = None,
    ) -> dict[str, float]:
        """Remove exposure to specified risk factors from the alpha vector."""
        if not alpha or not self.risk_factor_names:
            return alpha

        syms = [s for s in universe if s in alpha]
        if len(syms) < 3:
            return alpha

        alpha_vec = np.array([alpha[s] for s in syms])

        if risk_exposures is not None:
            # risk_exposures: (N, K) matrix
            K = risk_exposures.shape[1]
            residual = alpha_vec.copy()
            for k in range(K):
                factor_vec = risk_exposures[:, k]
                factor_vec = factor_vec - np.mean(factor_vec)
                norm_sq = np.dot(factor_vec, factor_vec)
                if norm_sq > 1e-10:
                    proj = np.dot(residual, factor_vec) / norm_sq * factor_vec
                    residual = residual - proj
        else:
            residual = alpha_vec

        # Re-center
        residual = residual - np.mean(residual)
        # Re-scale to unit variance
        std = np.std(residual)
        if std > 0:
            residual = residual / std

        return {syms[i]: float(residual[i]) for i in range(len(syms))}
