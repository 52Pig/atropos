"""Declarative factory for configured built-in and custom factor instances."""

from __future__ import annotations

from importlib import import_module
import re
from pathlib import Path
from typing import Any, Callable, Optional

from recall.base import Factor
from recall.library import (
    Beta,
    Illiquidity,
    Momentum,
    Reversal,
    RSI,
    Size,
    Turnover,
    ValueBP,
    ValueEP,
    Volatility,
)


BUILTIN_FACTORS = {
    factor_type.__name__: factor_type
    for factor_type in (
        Momentum,
        Volatility,
        Turnover,
        Size,
        ValueEP,
        ValueBP,
        Reversal,
        Illiquidity,
        RSI,
        Beta,
    )
}


def build_factors(
    specifications: list[dict[str, Any]],
    custom_factories: Optional[dict[str, Callable[..., Factor]]] = None,
) -> list[Factor]:
    """Create factors from JSON-safe type/params specifications."""
    factories = dict(BUILTIN_FACTORS)
    factories.update(custom_factories or {})
    factors = []
    names = set()
    for index, specification in enumerate(specifications):
        if not isinstance(specification, dict):
            raise ValueError(f"Factor specification {index} must be an object")
        params = specification.get("params", {})
        if not isinstance(params, dict):
            raise ValueError(
                f"Factor params for {specification.get('name', index)!r} must be an object"
            )
        script_name = specification.get("script")
        if script_name:
            if not re.fullmatch(r"recall_[A-Za-z0-9_]+", script_name):
                raise ValueError(f"Recall strategy script {script_name!r} must start with recall_")
            script_path = Path(__file__).resolve().parents[2] / "recall" / f"{script_name}.py"
            if not script_path.is_file():
                raise ValueError(f"Recall script not found: {script_path}")
            module = import_module(f"recall.{script_name}")
            factory = getattr(module, "create_factor", None)
            if not callable(factory):
                raise TypeError(
                    f"Recall script {script_name!r} must define create_factor(params, name)"
                )
            factor_name = specification.get("name", script_name)
            factor_params = dict(params)
            factor_params.pop("name", None)
            factor = factory(factor_params, factor_name)
            factor_type = script_name
        else:
            factor_type = specification.get("type")
            if factor_type not in factories:
                raise ValueError(
                    f"Unknown factor type {factor_type!r}. Available: {sorted(factories)}"
                )
            if "name" in specification:
                params = dict(params)
                params["name"] = specification["name"]
            factor = factories[factor_type](**params)
        if not isinstance(factor, Factor):
            raise TypeError(f"Factor factory {factor_type!r} did not return a Factor")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", factor.name):
            raise ValueError(
                f"Factor name {factor.name!r} must contain only letters, digits, dot, underscore or hyphen"
            )
        if factor.name in names:
            raise ValueError(f"Duplicate factor name: {factor.name}")
        names.add(factor.name)
        factors.append(factor)
    return factors
