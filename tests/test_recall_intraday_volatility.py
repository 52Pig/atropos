from datetime import datetime, timedelta

import pytest

from recall.recall_intraday_volatility import (
    CONTINUOUS_SESSIONS,
    compute_intraday_volatility_features,
)


def _minute_rows():
    rows = []
    for start, end in CONTINUOUS_SESSIONS:
        current = datetime.strptime(f"20250102{start}", "%Y%m%d%H%M")
        end_time = datetime.strptime(f"20250102{end}", "%Y%m%d%H%M")
        while current <= end_time:
            minute = current.strftime("%H%M")
            close = 100.0
            if minute == "1025":
                close = 99.0
            elif minute == "1026":
                close = 99.5
            rows.append([current.strftime("%Y%m%d%H%M%S"), close, close, close, close, 1.0, 1.0])
            current += timedelta(minutes=1)
    return rows


def test_intraday_volatility_features_separate_up_down_and_early_decline():
    features = compute_intraday_volatility_features(_minute_rows(), signal_date="20250102")

    assert features is not None
    assert features["intraday_upside_volatility"] > 0
    assert features["intraday_downside_volatility"] > features["intraday_upside_volatility"]
    assert features["intraday_total_volatility"] == pytest.approx(
        (
            features["intraday_upside_volatility"] ** 2
            + features["intraday_downside_volatility"] ** 2
        )
        ** 0.5
    )
    assert features["intraday_early_decline"] == pytest.approx(0.01)


def test_missing_continuous_minute_invalidates_features():
    rows = [row for row in _minute_rows() if row[0][8:12] != "1000"]

    assert compute_intraday_volatility_features(rows, signal_date="20250102") is None


def test_closing_auction_bars_do_not_change_intraday_features():
    rows = _minute_rows()
    expected = compute_intraday_volatility_features(rows, signal_date="20250102")
    rows.extend(
        [
            ["20250102145700", 90.0, 90.0, 90.0, 90.0, 1.0, 1.0],
            ["20250102150000", 120.0, 120.0, 120.0, 120.0, 1.0, 1.0],
        ]
    )

    assert compute_intraday_volatility_features(rows, signal_date="20250102") == expected


def test_future_date_rows_cannot_change_signal_day_features():
    rows = _minute_rows()
    expected = compute_intraday_volatility_features(rows, signal_date="20250102")
    future_rows = [
        [row[0].replace("20250102", "20250103"), 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] for row in rows
    ]

    assert (
        compute_intraday_volatility_features([*rows, *future_rows], signal_date="20250102")
        == expected
    )
