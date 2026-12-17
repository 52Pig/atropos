from datetime import date, timedelta

from backtest.recall_pipeline.incremental_evaluation import _fixed_row, _natural_row
from backtest.recall_pipeline.intraday_volatility_evaluation import _rolling_rows


def test_natural_expansion_reports_unique_candidate_quality():
    routes = {
        "momentum_60_skip_1": ["A", "B"],
        "intraday_upside_volatility": ["B", "C", "D"],
    }

    result = _natural_row(
        "momentum_plus_intraday_upside_volatility",
        "momentum_baseline",
        "2025-01-02",
        routes,
        {"C"},
        2,
        ("momentum_60_skip_1",),
        ("intraday_upside_volatility",),
        {"A", "B", "C", "D"},
    )

    assert result["baseline_candidate_count"] == 2
    assert result["augmented_candidate_count"] == 4
    assert result["unique_candidates_added"] == 2
    assert result["unique_target_hits_added"] == 1
    assert result["unique_precision"] == 0.5
    assert result["incremental_recall"] == 0.5


def test_fixed_pool_caps_at_budget_and_preserves_underfilled_baseline():
    routes = {
        "momentum_60_skip_1": [f"M{index}" for index in range(100)],
        "intraday_upside_volatility": [f"V{index}" for index in range(100)],
        "intraday_total_volatility": [f"T{index}" for index in range(100)],
        "intraday_downside_volatility": [f"D{index}" for index in range(100)],
        "intraday_early_decline": [f"E{index}" for index in range(100)],
        "g0_early_decline_control": [f"G{index}" for index in range(100)],
    }
    all_routes = tuple(sorted(routes))
    all_symbols = {symbol for candidates in routes.values() for symbol in candidates}

    result = _fixed_row(
        "momentum_plus_all_intraday_routes",
        "momentum_baseline",
        500,
        "2025-01-02",
        routes,
        {"M0", "V0", "T0"},
        3,
        all_routes,
        ("momentum_60_skip_1",),
        tuple(route for route in all_routes if route != "momentum_60_skip_1"),
        all_symbols,
    )

    assert result["baseline_candidate_count"] == 100
    assert result["baseline_fill_rate"] == 0.2
    assert result["augmented_candidate_count"] == 500
    assert result["augmented_fill_rate"] == 1.0


def test_rolling_stability_uses_month_end_252_session_windows():
    first_day = date(2021, 1, 1)
    rows = [
        {
            "signal_date": (first_day + timedelta(days=index)).isoformat(),
            "added_routes": "intraday_total_volatility",
            "incremental_recall": 0.01,
        }
        for index in range(365)
    ]

    results = _rolling_rows({"momentum_plus_intraday_total_volatility": rows}, {})

    assert len(results) == 4
    assert all(result["paired_days"] == 252 for result in results)
    assert all(result["mean_delta_recall_full_days"] == 0.01 for result in results)
