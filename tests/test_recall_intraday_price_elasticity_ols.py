import json
from datetime import date, timedelta

import numpy as np

from recall.recall_intraday_price_elasticity_ols import (
    IntradayPriceElasticityOLS,
    _historical_amount_medians,
)
from backtest.recall_pipeline.intraday_price_elasticity_audit import SLOTS


def _session_dates(count):
    result = []
    current = date(2021, 1, 4)
    while len(result) < count:
        if current.weekday() < 5:
            result.append(current)
        current += timedelta(days=1)
    return result


def _partition_payload(day, *, signal=False):
    payload = {}
    for symbol in ("000001", "000002", "000003"):
        rows = []
        for index, slot in enumerate(SLOTS):
            x = (index - len(SLOTS) / 2) / len(SLOTS) if signal else 0.0
            minute_return = 0.002 * x if signal else 0.0
            open_price = 10.0
            close_price = open_price * np.exp(minute_return)
            rows.append(
                [
                    f"{day:%Y%m%d}{slot}00",
                    open_price,
                    close_price,
                    max(open_price, close_price) * 1.001,
                    min(open_price, close_price) * 0.999,
                    1,
                    100.0 * np.exp(x),
                ]
            )
        payload[symbol] = {
            "i": {
                "trade_date": f"{day:%Y%m%d}",
                "feature_frequency": "daily",
                "feature_cutoff": "after_close",
                "front_adjusted": False,
                "adjustment_basis_uses_future_actions": False,
            },
            "d": rows,
        }
    return payload


def test_historical_amount_medians_vectorize_positive_observation_rule():
    history = np.full((20, 3), np.nan)
    history[:18, 0] = np.arange(1, 19, dtype=float)
    history[:17, 1] = np.arange(1, 18, dtype=float)
    history[:19, 2] = np.arange(1, 20, dtype=float)
    history[0, 2] = 0.0

    result = _historical_amount_medians(history)

    np.testing.assert_allclose(result[0], 9.5)
    assert np.isnan(result[1])
    np.testing.assert_allclose(result[2], 10.5)


def test_ols_factor_uses_only_prior_sessions_and_keeps_positive_scores(tmp_path):
    dates = _session_dates(21)
    year_root = tmp_path / "2021"
    year_root.mkdir()
    for index, day in enumerate(dates):
        path = year_root / f"hs_quant_base_{day:%Y%m%d}.json"
        path.write_text(json.dumps(_partition_payload(day, signal=index == 20)), encoding="utf-8")

    factor = IntradayPriceElasticityOLS(str(tmp_path), "r18_ols")
    scores = factor.compute(["000001", "000002", "000003"], dates[-1], None)

    assert set(scores) == {"000001", "000002", "000003"}
    assert all(score > 0 for score in scores.values())
    assert factor.preprocess({"positive": 1.0, "zero": 0.0, "negative": -1.0}) == {"positive": 1.0}


def test_ols_factor_rejects_out_of_order_dates(tmp_path):
    dates = _session_dates(2)
    year_root = tmp_path / "2021"
    year_root.mkdir()
    for day in dates:
        (year_root / f"hs_quant_base_{day:%Y%m%d}.json").write_text("{}", encoding="utf-8")
    factor = IntradayPriceElasticityOLS(str(tmp_path), "r18_ols")
    factor.compute([], dates[-1], None)

    try:
        factor.compute([], dates[0], None)
    except ValueError as exc:
        assert "chronological" in str(exc)
    else:
        raise AssertionError("Out-of-order factor dates must be rejected")
