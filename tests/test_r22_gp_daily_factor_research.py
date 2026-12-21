import json

import numpy as np
import pandas as pd
import pytest

from backtest.recall_pipeline.gp_daily_factor_research import (
    VERSION_ROUTES,
    _holm_adjusted,
    _freeze_baseline_candidates,
    _greedy_nearest_match_indices,
    _mature_signal_indices,
    build_scores,
    cross_sectional_rank,
    cross_sectional_percentile,
    rolling_covariance,
    rolling_std,
)


def test_rolling_covariance_uses_sample_denominator_and_full_window():
    x = np.array([[1.0], [2.0], [3.0]])
    y = np.array([[2.0], [4.0], [6.0]])

    result = rolling_covariance(x, y, 3)

    assert np.isnan(result[:2]).all()
    assert result[2, 0] == 2.0


def test_rolling_windows_reject_missing_observations_without_filling():
    values = np.array([[1.0], [np.nan], [3.0], [4.0], [5.0]])

    result = rolling_std(values, 3)

    assert np.isnan(result[:3]).all()
    assert np.isfinite(result[4, 0])


def test_greedy_nearest_matches_are_one_to_one_and_keep_first_ties():
    distances = np.array([[1.0, 1.0, 2.0], [0.5, 2.0, 3.0], [0.1, 0.2, 0.3]])

    assert _greedy_nearest_match_indices(distances) == [0, 1, 2]
    assert _greedy_nearest_match_indices(distances[:2]) == [0, 1]


def test_confirmation_excludes_signals_without_five_sessions_inside_end_date():
    calendar = pd.bdate_range("2020-12-18", periods=10)
    end = calendar[-1].date()

    indices = _mature_signal_indices(calendar, calendar[0].date(), end)

    assert len(indices) == 5
    assert calendar[indices[-1] + 5].date() == end


def test_cross_sectional_percentile_keeps_missing_values_missing():
    values = np.array([[10.0, 20.0, np.nan]])

    result = cross_sectional_percentile(values)

    np.testing.assert_allclose(result[0, :2], [0.5, 1.0])
    assert np.isnan(result[0, 2])


def test_cross_sectional_rank_uses_average_ties_and_excludes_missing_values():
    values = np.array([[10.0, 10.0, 20.0, np.nan]])

    result = cross_sectional_rank(values)

    np.testing.assert_allclose(result[0, :3], [1.5, 1.5, 3.0])
    assert np.isnan(result[0, 3])


def test_v03_registers_nine_frozen_versions_and_three_candidate_routes():
    assert len(VERSION_ROUTES) == 9
    assert VERSION_ROUTES["v7_f010_plus_f008"] == (
        "r22_v03_f010_percentile",
        "r22_v03_f008_reverse",
    )
    assert VERSION_ROUTES["v9_f010_f008_f006"] == (
        "r22_v03_f010_percentile",
        "r22_v03_f008_reverse",
        "r22_v03_f006_reverse",
    )


def test_baseline_candidate_manifest_requires_complete_route_date_coverage(tmp_path):
    baseline_root = tmp_path / "baseline-run"
    dates = [pd.Timestamp("2020-01-02").date(), pd.Timestamp("2020-01-03").date()]
    for route in ("momentum_60_skip_1", "intraday_price_elasticity_ols", "r10_trend_band"):
        route_root = baseline_root / "recall" / "holdings" / route
        route_root.mkdir(parents=True)
        for day in dates:
            (route_root / f"{day:%Y%m%d}.csv").write_text("date,symbol\n", encoding="utf-8")

    manifest_path = _freeze_baseline_candidates(baseline_root, dates)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "candidate_generation_complete"
    assert manifest["route_files"]["momentum_60_skip_1"]["signal_days"] == 2

    missing_path = baseline_root / "recall" / "holdings" / "r10_trend_band" / "20200103.csv"
    missing_path.unlink()
    with pytest.raises(ValueError, match="Incomplete baseline candidates"):
        _freeze_baseline_candidates(baseline_root, dates)


def test_scores_are_missing_outside_the_pit_eligible_universe(tmp_path):
    dates = pd.bdate_range("2020-01-01", periods=18).strftime("%Y-%m-%d").tolist()
    panel_dir = tmp_path / "market"
    panel_dir.mkdir()
    calendar = pd.DataFrame({"date": dates})
    calendar.to_csv(panel_dir / "000300.csv", index=False)
    for symbol_index in range(1, 6):
        close = 10.0 + symbol_index + np.arange(len(dates)) * (symbol_index / 100)
        frame = pd.DataFrame(
            {
                "date": dates,
                "open": close * 0.99,
                "high": close * 1.02,
                "low": close * 0.98,
                "close": close,
                "volume": 1000 + symbol_index * 10,
                "amount": 1_000_000 + symbol_index * 1000,
                "adj_factor": 1.0,
            }
        )
        frame.to_csv(panel_dir / f"{symbol_index:06d}.csv", index=False)

    universe = {day: {"000002", "000003"} for day in dates}
    symbols, calendar, scores = build_scores(panel_dir, universe)
    excluded_position = symbols.index("000004")

    assert np.isnan(scores["r22_v03_f010_percentile"][0][15, excluded_position])
    assert np.isfinite(scores["r22_v03_f010_percentile"][0][15, symbols.index("000002")])


def test_holm_adjustment_is_monotone_and_bounded():
    result = _holm_adjusted({"a": 0.01, "b": 0.02, "c": 0.5})

    assert result["a"]["holm_adjusted_p"] == 0.03
    assert result["b"]["holm_adjusted_p"] == 0.04
    assert result["c"]["holm_adjusted_p"] == 0.5
