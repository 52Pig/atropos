from datetime import date

import pytest

from market_data.prepare_pit_daily import daily_bar


def minute_record():
    return {
        "i": {
            "trade_date": "20210104",
            "adjustment_weight": 10,
            "front_adjusted": False,
            "adjustment_basis_uses_future_actions": False,
            "post_close": {
                "bar_open": 100,
                "bar_high": 125,
                "bar_low": 90,
                "bar_close": 115,
                "daily_volume": 5,
                "daily_amount": 0.6,
                "pre_close": 95,
            },
        },
        "d": [
            ["20210104093100", 100, 110, 120, 90, 2, 0.2],
            ["20210104150000", 110, 115, 125, 105, 3, 0.4],
        ],
    }


def test_pit_aggregation_uses_open_close_high_low_order_and_preserves_units():
    values, _ = daily_bar(minute_record(), date(2021, 1, 4))
    assert values == pytest.approx([10, 12.5, 9, 11.5, 500, 6000, 10, 9.5])


def test_pit_aggregation_rejects_future_adjustments_and_mismatched_reference():
    record = minute_record()
    record["i"]["adjustment_basis_uses_future_actions"] = True
    with pytest.raises(ValueError, match="future actions"):
        daily_bar(record, date(2021, 1, 4))
    record = minute_record()
    record["i"]["post_close"]["bar_close"] = 120
    with pytest.raises(ValueError, match="close disagrees"):
        daily_bar(record, date(2021, 1, 4))
