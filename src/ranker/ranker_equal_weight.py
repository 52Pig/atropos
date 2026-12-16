"""Baseline ranker for merging scores from independent recall routes."""

import math

import numpy as np


class EqualWeightFactorRanker:
    """Rank nominated candidates by their average selected-factor z-score."""

    model_type = "equal_weight_factor_ranker"

    def score(self, factor_scores: dict[str, dict[str, float]]) -> dict[str, float]:
        scores = {}
        for symbol, values in factor_scores.items():
            finite = [float(value) for value in values.values() if math.isfinite(float(value))]
            if finite:
                scores[symbol] = float(np.mean(finite))
        return scores
