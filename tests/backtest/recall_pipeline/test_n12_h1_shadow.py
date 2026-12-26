from __future__ import annotations

from datetime import date

import pytest

from backtest.recall_pipeline.n12_h1_shadow import _extract_daily_bar


def test_extract_daily_bar_preserves_raw_and_adjusted_price_basis() -> None:
    day = date(2026, 12, 25)
    record = {
        "i": {
            "adjustment_weight": 10.0,
            "adjustment_basis_uses_future_actions": False,
        },
        "d": [
            ["20261225093100", 100.0, 101.0, 102.0, 99.0, 1000.0],
            ["20261225150100", 120.0, 120.0, 121.0, 119.0, 1000.0],
        ],
    }

    result = _extract_daily_bar("000001", record, day)

    assert result == {
        "date": "2026-12-25",
        "symbol": "000001",
        "high": pytest.approx(12.1),
        "low": pytest.approx(9.9),
        "close": pytest.approx(12.0),
        "volume": 1000.0,
        "adj_factor": 10.0,
    }
    assert result["close"] * result["adj_factor"] == pytest.approx(120.0)


def test_extract_daily_bar_rejects_adjustment_using_future_actions() -> None:
    record = {
        "i": {
            "adjustment_weight": 10.0,
            "adjustment_basis_uses_future_actions": True,
        },
        "d": [["20261225150100", 120.0, 120.0, 121.0, 119.0, 1000.0]],
    }

    assert _extract_daily_bar("000001", record, date(2026, 12, 25)) is None
