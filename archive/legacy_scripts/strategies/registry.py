"""Strategy registry for named lookup and CLI-driven selection."""

from typing import Optional, Type

from .base import Strategy


class StrategyRegistry:
    """Maps strategy names to constructor arguments for dynamic instantiation."""

    _strategies: dict[str, dict] = {}

    @classmethod
    def register(
        cls,
        name: str,
        strategy_cls: Type[Strategy],
        **default_kwargs,
    ) -> None:
        cls._strategies[name] = {
            "cls": strategy_cls,
            "kwargs": default_kwargs,
        }

    @classmethod
    def create(cls, name: str, **override_kwargs) -> Optional[Strategy]:
        entry = cls._strategies.get(name)
        if entry is None:
            return None
        kwargs = {**entry["kwargs"], **override_kwargs}
        return entry["cls"](**kwargs)

    @classmethod
    def list_strategies(cls) -> list[str]:
        return sorted(cls._strategies.keys())

    @classmethod
    def get_info(cls, name: str) -> Optional[dict]:
        return cls._strategies.get(name)

    @classmethod
    def clear(cls) -> None:
        cls._strategies.clear()
