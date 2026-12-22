from datetime import date
from decimal import Decimal

from backtest.recall_pipeline.r21_same_month_limit_up import _board_ratio, _event_row, _limit_price


def test_board_ratios_cover_registered_markets():
    assert _board_ratio("000001")[1] == Decimal("0.10")
    assert _board_ratio("688001")[1] == Decimal("0.20")
    assert _board_ratio("300001")[1] == Decimal("0.20")
    assert _board_ratio("830001")[1] == Decimal("0.30")


def test_limit_price_uses_half_up_cent_rounding():
    assert _limit_price(10.005, Decimal("0.10")) == 11.01
    assert _limit_price(10.00, Decimal("0.20")) == 12.00


def test_first_listing_day_is_a_separate_boundary_value():
    first = date(2021, 1, 4)
    info = {"post_close": {"pre_close": 10.0, "bar_close": 11.0, "bar_high": 11.0}}
    rows = [["20210104093100", 10.0, 11.0, 11.0, 10.0]]
    assert _event_row("000001", info, rows, first, first) is None
