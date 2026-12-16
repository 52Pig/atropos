from datetime import date
from pathlib import Path
from types import SimpleNamespace
import math

import pytest

from backtest.recall_pipeline.config import RecallPipelineConfig
from backtest.recall_pipeline.factors import build_factors
from backtest.recall_pipeline.point_in_time import PointInTimeDataSource


def test_nontrend_config_and_asof_scores():
    config = RecallPipelineConfig.from_json(
        Path(__file__).resolve().parents[1] / "config/recall_nontrend.json"
    )
    factors = build_factors(config.factors)
    assert [f.name for f in factors] == ["float_activity", "cost_discount", "high_pe"]
    day = date(2024, 6, 3)

    def snapshot(symbols, when, fields):
        assert when == day
        return {"a": {"market_cap": 5000, "pe_ratio": 40}, "b": {"market_cap": 0, "pe_ratio": -2}}

    def bar(symbol, when):
        assert when == day
        if symbol == "c":
            return None
        return SimpleNamespace(
            low=9, high=11, close=9.5, volume=100, amount=1000 if symbol == "a" else 100000
        )

    source = PointInTimeDataSource(SimpleNamespace(get_bar=bar, get_fundamentals=snapshot), day)
    for factor, expected in zip(factors, [math.log(0.2), 0.05, math.log(40)]):
        scores = factor.compute(["a", "b", "c"], day, source)
        assert scores["a"] == pytest.approx(expected)
        assert math.isnan(scores["b"]) and math.isnan(scores["c"])
        assert set(factor.preprocess(scores)) == {"a"}
