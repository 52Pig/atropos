"""Signal pipeline: converts factor scores into target portfolio weights.

Flow: factors -> combined alpha -> neutralization -> ranking -> target weights
"""

from dataclasses import dataclass, field
from datetime import date as DateType
from typing import Optional


@dataclass
class Signal:
    """Alpha signal produced by the factor model for a given date."""

    timestamp: DateType
    alpha_vector: dict[str, float]  # symbol -> raw alpha (higher = better)
    factor_scores: dict[str, dict[str, float]] = field(
        default_factory=dict
    )  # symbol -> {factor: value}
    expected_returns: dict[str, float] = field(default_factory=dict)
    model_name: str = ""

    def top_symbols(self, n: int = 50) -> list[str]:
        sorted_symbols = sorted(self.alpha_vector, key=self.alpha_vector.get, reverse=True)
        return sorted_symbols[:n]

    def positive_symbols(self) -> list[str]:
        return [s for s, v in self.alpha_vector.items() if v > 0]

    def rank(self) -> dict[str, int]:
        sorted_syms = sorted(self.alpha_vector, key=self.alpha_vector.get, reverse=True)
        return {s: i for i, s in enumerate(sorted_syms)}


class SignalPipeline:
    """Orchestrates the factor -> alpha -> signal pipeline."""

    def __init__(
        self,
        factor_set=None,  # FactorSet
        combinator=None,  # FactorCombinator
        neutralizer=None,  # callable: alpha -> alpha
        decay_half_life: int = 0,  # 0 = no decay
    ):
        self.factor_set = factor_set
        self.combinator = combinator
        self.neutralizer = neutralizer
        self.decay_half_life = decay_half_life
        self._previous_alpha: dict[str, float] = {}

    def generate(
        self,
        universe: list[str],
        timestamp: DateType,
        data_source,
    ) -> Optional[Signal]:
        """Run the full pipeline and return a Signal."""
        if self.factor_set is None:
            return None

        # Step 1: compute all factors
        factor_scores = self.factor_set.evaluate_all(universe, timestamp, data_source)

        # Step 2: combine into a single alpha vector
        if self.combinator:
            alpha = self.combinator.combine(factor_scores, timestamp)
        else:
            # Default: equal weight mean
            alpha = {}
            for sym, factors in factor_scores.items():
                if factors:
                    alpha[sym] = sum(factors.values()) / len(factors)

        # Step 3: neutralize
        if self.neutralizer:
            alpha = self.neutralizer.neutralize(alpha, universe, timestamp, data_source)

        # Step 4: apply signal decay
        if self.decay_half_life > 0 and self._previous_alpha:
            import math

            decay = math.exp(math.log(0.5) / self.decay_half_life)
            for sym in alpha:
                prev = self._previous_alpha.get(sym, 0.0)
                alpha[sym] = decay * prev + (1 - decay) * alpha[sym]

        self._previous_alpha = alpha.copy()

        return Signal(
            timestamp=timestamp,
            alpha_vector=alpha,
            factor_scores=factor_scores,
            model_name="signal_pipeline",
        )

    def reset(self) -> None:
        self._previous_alpha.clear()
