from __future__ import annotations

import numpy as np

from recall.recall_multi_period_discount import (
    DISCOUNT_ROUTE,
    MAIN_ROUTE,
    TREND_ROUTE,
    score_routes,
)


def _arrays():
    close = np.linspace(10.0, 20.0, 676)
    high = close + 0.2
    low = close - 0.2
    close[400:430] = np.linspace(15.0, 14.0, 30)
    high[500] = 25.0
    low[500] = 24.8
    close[500] = 24.9
    low[495:506] = np.array([24.9, 24.9, 24.9, 24.9, 24.9, 24.8, 24.9, 24.9, 24.9, 24.9, 24.9])
    close[-4:] = [19.5, 19.7, 19.9, 20.2]
    high[-4:] = [19.6, 19.8, 20.0, 20.3]
    low[-4:] = [19.3, 19.5, 19.7, 20.0]
    return close, high, low


def test_r10_rejects_missing_long_window_without_filling():
    close, high, low = _arrays()
    close[100] = np.nan
    result = score_routes(close, high, low, close[-236:], high[-236:], low[-236:])
    assert result[TREND_ROUTE].reject_reason == "insufficient_minute_history"


def test_r10_returns_all_route_names_for_valid_shape():
    close, high, low = _arrays()
    result = score_routes(close, high, low, close[-236:], high[-236:], low[-236:])
    assert set(result) == {TREND_ROUTE, DISCOUNT_ROUTE, MAIN_ROUTE}
    assert result[TREND_ROUTE].reject_reason in {
        "",
        "no_trend_alignment",
        "no_confirmed_swing",
        "outside_discount_zone",
    }
