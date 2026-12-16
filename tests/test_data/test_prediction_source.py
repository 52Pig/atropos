"""Tests for PredictionDataSource."""

import csv
import os
import tempfile
from datetime import date

import pytest

from market_data.prediction_source import PredictionDataSource


@pytest.fixture
def sample_predictions_csv():
    """Create a mock predictions CSV for testing."""
    tmp = tempfile.mktemp(suffix=".csv")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "stock_code",
                "date",
                "composite_score",
                "pred_next_1d_buy_timing",
                "pred_next_2d_log_return",
                "pred_next_2d_rank_score",
                "pred_next_2d_sector_strength",
                "pred_next_2d_log_return_over_sectors",
                "pred_next_2d_market_positive_log_return",
                "pred_next_2d_7d_max_drawdown",
                "pred_has_limit_in_next_3d",
            ]
        )
        # 5 stocks, 3 days
        for d in ["20260102", "20260103", "20260104"]:
            for i, sym in enumerate(
                ["000001.SZ", "000002.SZ", "600000.SH", "600001.SH", "000300.SZ"]
            ):
                score = 80.0 - i * 10 + (int(d) % 10)
                writer.writerow(
                    [
                        sym,
                        d,
                        round(score, 1),
                        round(0.5 + i * 0.05, 3),
                        round(0.01 + i * 0.005, 4),
                        round(0.6 + i * 0.03, 3),
                        round(0.5 + i * 0.02, 3),
                        round(0.4 + i * 0.04, 3),
                        round(0.7 - i * 0.02, 3),
                        round(0.03 + i * 0.005, 4),
                        round(0.1 + i * 0.01, 3),
                    ]
                )
    yield tmp
    os.unlink(tmp)


class TestPredictionDataSource:
    def test_load_csv(self, sample_predictions_csv):
        source = PredictionDataSource(sample_predictions_csv).load()
        assert source._loaded
        assert len(source.stocks) == 5
        assert len(source.dates) == 3

    def test_get_composite_score(self, sample_predictions_csv):
        source = PredictionDataSource(sample_predictions_csv).load()
        score = source.get_composite_score("000001.SZ", date(2026, 1, 2))
        assert score is not None
        assert score > 70

    def test_get_alpha_vector(self, sample_predictions_csv):
        source = PredictionDataSource(sample_predictions_csv).load()
        symbols = ["000001.SZ", "000002.SZ", "600000.SH"]
        alpha = source.get_alpha_vector(symbols, date(2026, 1, 2))
        assert len(alpha) == 3
        # 000001.SZ should have the highest score
        assert alpha["000001.SZ"] > alpha["000002.SZ"]

    def test_get_top_stocks(self, sample_predictions_csv):
        source = PredictionDataSource(sample_predictions_csv).load()
        top = source.get_top_stocks(date(2026, 1, 2), top_k=3)
        assert len(top) == 3
        # 000001.SZ should be first (highest score)
        assert top[0] == "000001.SZ"

    def test_get_prediction_target(self, sample_predictions_csv):
        source = PredictionDataSource(sample_predictions_csv).load()
        val = source.get_prediction("000001.SZ", date(2026, 1, 2), "pred_next_2d_log_return")
        assert val is not None
        assert isinstance(val, float)

    def test_missing_date(self, sample_predictions_csv):
        source = PredictionDataSource(sample_predictions_csv).load()
        alpha = source.get_alpha_vector(["000001.SZ"], date(2025, 12, 31))
        assert alpha["000001.SZ"] == 0.0

    def test_stats(self, sample_predictions_csv):
        source = PredictionDataSource(sample_predictions_csv).load()
        stats = source.stats()
        assert stats["total_dates"] == 3
        assert stats["total_stocks"] == 5
        assert stats["score_mean"] > 0
        assert len(stats["target_columns"]) == 8

    def test_date_range(self, sample_predictions_csv):
        source = PredictionDataSource(sample_predictions_csv).load()
        start, end = source.date_range()
        assert start == date(2026, 1, 2)
        assert end == date(2026, 1, 4)

    def test_has_prediction(self, sample_predictions_csv):
        source = PredictionDataSource(sample_predictions_csv).load()
        assert source.has_prediction("000001.SZ", date(2026, 1, 2))
        assert not source.has_prediction("000001.SZ", date(2025, 12, 31))
