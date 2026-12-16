"""Factor base class and FactorSet for multi-factor models.

A Factor produces a cross-sectional score for each symbol in a universe
on a given date. Higher scores predict higher forward returns.
"""

from abc import ABC, abstractmethod
from datetime import date as DateType
from typing import Optional

import numpy as np


class Factor(ABC):
    """Base class for all alpha factors.

    A factor computes a cross-sectional score for each symbol in a universe.
    Higher values should be associated with higher expected returns.
    """

    def __init__(self, name: str = ""):
        self.name = name or self.__class__.__name__

    @abstractmethod
    def compute(
        self,
        universe: list[str],
        date: DateType,
        data_source,
    ) -> dict[str, float]:
        """Compute factor values for all symbols at a given date.

        Args:
            universe: valid symbols for this date (suspensions filtered)
            date: the current simulation date
            data_source: DataSource for accessing bar/fundamental data

        Returns:
            dict mapping symbol -> raw factor value
        """
        ...

    def preprocess(self, values: dict[str, float]) -> dict[str, float]:
        """Standard preprocessing: winsorize extremes, z-score standardize.

        Override for custom preprocessing.
        """
        if not values:
            return {}
        syms = list(values)
        arr = np.asarray([values[symbol] for symbol in syms], dtype=float)
        valid = np.isfinite(arr)
        if not valid.any():
            return {}

        clean = arr[valid]
        mean = float(np.mean(clean))
        std = float(np.std(clean))
        if std > 0:
            clean = np.clip(clean, mean - 3 * std, mean + 3 * std)
        mean = float(np.mean(clean))
        std = float(np.std(clean))
        processed = (clean - mean) / std if std > 0 else np.zeros_like(clean)
        valid_symbols = [symbol for symbol, is_valid in zip(syms, valid) if is_valid]
        return {symbol: float(processed[index]) for index, symbol in enumerate(valid_symbols)}

    def requires(self) -> list[str]:
        """Return list of data fields needed beyond OHLCV bars.

        e.g., ['market_cap', 'pe_ratio', 'pb_ratio']
        """
        return []


class FactorSet:
    """A collection of Factor instances evaluated together.

    Provides batch evaluation and the compute_universe_factor_matrix method
    that returns a (N_symbols, K_factors) numpy array.
    """

    def __init__(self, factors: Optional[list[Factor]] = None):
        self._factors: list[Factor] = factors or []

    def add(self, factor: Factor) -> None:
        self._factors.append(factor)

    def remove(self, name: str) -> None:
        self._factors = [f for f in self._factors if f.name != name]

    def names(self) -> list[str]:
        return [f.name for f in self._factors]

    def evaluate_all(
        self,
        universe: list[str],
        date: DateType,
        data_source,
    ) -> dict[str, dict[str, float]]:
        """Evaluate all factors and return {symbol: {factor_name: value}}.

        Preprocessing is applied per-factor.
        """
        result = {sym: {} for sym in universe}

        for factor in self._factors:
            raw = factor.compute(universe, date, data_source)
            processed = factor.preprocess(raw)
            for sym in universe:
                if sym in processed:
                    result[sym][factor.name] = processed[sym]
                else:
                    result[sym][factor.name] = 0.0

        return result

    def factor_matrix(
        self,
        universe: list[str],
        date: DateType,
        data_source,
    ) -> tuple[np.ndarray, list[str]]:
        """Return (N_symbols x K_factors) numpy array and ordered symbol list.

        Symbols without values for a factor get NaN filled.
        """
        scores = self.evaluate_all(universe, date, data_source)
        K = len(self._factors)
        N = len(universe)

        matrix = np.full((N, K), np.nan)
        for i, sym in enumerate(universe):
            for j, factor in enumerate(self._factors):
                matrix[i, j] = scores.get(sym, {}).get(factor.name, np.nan)

        return matrix, universe

    def __len__(self) -> int:
        return len(self._factors)
