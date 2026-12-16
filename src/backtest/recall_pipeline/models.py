"""Pluggable selection and allocation baselines for the reserved model stages."""

from __future__ import annotations

from typing import Any, Callable, Optional

from portfolio.allocation import ScoreSoftmaxAllocator
from ranker.ranker_equal_weight import EqualWeightFactorRanker


def build_selection_model(
    configuration: dict[str, Any],
    custom_factories: Optional[dict[str, Callable[..., Any]]] = None,
) -> Any:
    model_type = configuration.get("type", "equal_weight_factor_ranker")
    factories = dict(custom_factories or {})
    if model_type in factories:
        model = factories[model_type](configuration)
        if not callable(getattr(model, "score", None)):
            raise TypeError(f"Selection model {model_type!r} must provide score(candidates)")
        return model
    if model_type != EqualWeightFactorRanker.model_type:
        raise ValueError(
            f"Selection model {model_type!r} is not registered. "
            "Implement the stage model adapter before selecting it."
        )
    return EqualWeightFactorRanker()


def build_allocation_model(
    configuration: dict[str, Any],
    default_target: float,
    default_cap: float,
    custom_factories: Optional[dict[str, Callable[..., Any]]] = None,
) -> Any:
    model_type = configuration.get("type", "score_softmax")
    factories = dict(custom_factories or {})
    if model_type in factories:
        model = factories[model_type](configuration)
        if not callable(getattr(model, "allocate", None)):
            raise TypeError(f"Allocation model {model_type!r} must provide allocate(scores)")
        return model
    if model_type != ScoreSoftmaxAllocator.model_type:
        raise ValueError(
            f"Allocation model {model_type!r} is not registered. "
            "Implement the stage model adapter before selecting it."
        )
    return ScoreSoftmaxAllocator(
        target_invested_weight=float(configuration.get("target_invested_weight", default_target)),
        maximum_position_weight=float(configuration.get("maximum_position_weight", default_cap)),
        temperature=float(configuration.get("temperature", 1.0)),
    )
