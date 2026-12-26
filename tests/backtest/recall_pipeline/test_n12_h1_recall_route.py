from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.recall_pipeline.n12_h1_recall_route import COMPONENTS, _features, _rank_day


def test_features_use_prior_high_low_and_adjusted_close_returns() -> None:
    dates = pd.bdate_range("2024-01-01", periods=82)
    bars = pd.DataFrame(
        {
            "date": dates.astype(str),
            "high": np.arange(82, dtype=float) + 11,
            "low": np.arange(82, dtype=float) + 9,
            "close": np.arange(82, dtype=float) + 10,
            "volume": np.ones(82),
            "adj_factor": np.ones(82),
            "prev_close": np.arange(82, dtype=float) + 10,
        }
    )

    features = _features(bars)
    row = features.iloc[61]

    assert row["range_width_20d"] == (71 / 50) - 1
    assert row["range_width_60d"] == (71 / 10) - 1
    assert np.isfinite(row["volatility_20d"])
    assert row["amplitude"] == 2 / 71


def test_future_bars_do_not_change_prior_h1_features() -> None:
    dates = pd.bdate_range("2024-01-01", periods=100)
    bars = pd.DataFrame(
        {
            "date": dates.astype(str),
            "high": np.arange(100, dtype=float) + 11,
            "low": np.arange(100, dtype=float) + 9,
            "close": np.arange(100, dtype=float) + 10,
            "volume": np.ones(100),
            "adj_factor": np.ones(100),
            "prev_close": np.arange(100, dtype=float) + 10,
        }
    )

    before = _features(bars.iloc[:82]).iloc[-1]
    after = _features(bars).iloc[81]

    assert before[list(COMPONENTS)].equals(after[list(COMPONENTS)])


def test_rank_day_breaks_score_ties_by_symbol_and_caps_candidates() -> None:
    rows = [
        {"symbol": symbol, **dict.fromkeys(COMPONENTS, 1.0)}
        for symbol in ("000003", "000001", "000002")
    ]

    selected = _rank_day(rows, top_k=2)

    assert [row["symbol"] for row in selected] == ["000001", "000002"]
    assert all(0 <= row["score"] <= 1 for row in selected)


def test_rank_day_drops_rows_with_missing_required_component() -> None:
    rows = [
        {"symbol": "000001", **dict.fromkeys(COMPONENTS, 1.0)},
        {"symbol": "000002", **dict.fromkeys(COMPONENTS, 1.0)},
    ]
    rows[1]["amplitude"] = np.nan

    selected = _rank_day(rows, top_k=100)

    assert [row["symbol"] for row in selected] == ["000001"]
