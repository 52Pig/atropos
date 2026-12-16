"""Stage 3 conversion from model scores to stock and cash weights."""

import numpy as np


class ScoreSoftmaxAllocator:
    """Convert selected model scores into capped long weights plus cash."""

    model_type = "score_softmax"

    def __init__(
        self,
        target_invested_weight: float = 0.95,
        maximum_position_weight: float = 0.10,
        temperature: float = 1.0,
    ):
        if not 0 <= target_invested_weight <= 1:
            raise ValueError("target_invested_weight must be in [0, 1]")
        if not 0 < maximum_position_weight <= 1:
            raise ValueError("maximum_position_weight must be in (0, 1]")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.target_invested_weight = target_invested_weight
        self.maximum_position_weight = maximum_position_weight
        self.temperature = temperature

    def allocate(self, scores: dict[str, float]) -> tuple[dict[str, float], float]:
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        if not ordered or self.target_invested_weight == 0:
            return {}, 1.0
        target = self.target_invested_weight
        cap = self.maximum_position_weight
        names = [symbol for symbol, _ in ordered]
        values = np.asarray([score for _, score in ordered], dtype=float)
        shifted = (values - float(np.max(values))) / self.temperature
        raw = np.exp(np.clip(shifted, -60, 0))

        weights = np.zeros(len(names), dtype=float)
        active = np.ones(len(names), dtype=bool)
        remaining = target
        while active.any():
            active_indices = np.flatnonzero(active)
            active_raw = raw[active_indices]
            if active_raw.sum() <= 0:
                break
            tentative = active_raw / active_raw.sum() * remaining
            over_cap = tentative > cap + 1e-12
            if not over_cap.any():
                weights[active_indices] = tentative
                break
            capped_indices = active_indices[over_cap]
            weights[capped_indices] = cap
            remaining -= cap * len(capped_indices)
            active[capped_indices] = False
            if remaining <= 0:
                break
        weights = np.minimum(weights, cap)
        invested = float(weights.sum())
        return (
            {symbol: float(weight) for symbol, weight in zip(names, weights) if weight > 0},
            max(0.0, 1.0 - invested),
        )
