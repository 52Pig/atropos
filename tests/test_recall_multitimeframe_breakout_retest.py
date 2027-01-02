"""N-26 regression tests using synthetic daily and minute PIT bars."""

from datetime import date
import hashlib
import json

import numpy as np
import pytest

from backtest.recall_pipeline.intraday_price_elasticity_audit import SLOTS
from recall.daily_selection import prepare_window
from recall.recall_multitimeframe_breakout_retest import (
    _daily_context,
    _minute_confirmation,
    _session,
    _support_confirmation,
    _support_context,
    _strict_support_confirmation,
    _mid_support_context,
    _ultra_support_confirmation,
    create_factor,
)

DAY = date(2021, 1, 4)


def _panel():
    close = np.linspace(9.0, 9.9, 70)
    close[-1] = 10.1
    high = close + 0.04
    low = close - 0.12
    high[-5] = 10.0
    low[-8] = 9.6
    bars = np.column_stack(
        [close - 0.03, high, low, close, np.ones((70, 3)), np.r_[close[0], close[:-1]]]
    )
    return prepare_window(bars[:, None], np.ones((70, 1), bool), np.ones(1), ["000001"], DAY)


def _minutes():
    close = np.full(236, 9.99)
    close[50:53] = 10.04
    close[53:] = np.linspace(10.005, 10.1, 183)
    volume = np.full(236, 10.0)
    volume[50:53] = 20.0
    return close, close - 0.005, volume


def _record():
    close, low, volume = _minutes()
    return {
        "i": dict(
            trade_date="20210104",
            feature_frequency="daily",
            feature_cutoff="after_close",
            front_adjusted=False,
            adjustment_basis_uses_future_actions=False,
        ),
        "d": [
            ["20210104" + slot + "00", c, c, c, lo, v]
            for slot, c, lo, v in zip(SLOTS, close, low, volume)
        ],
    }


def test_pivots_are_confirmed_before_signal_day():
    panel = _panel()
    valid, resistance, *_ = _daily_context(panel)
    assert valid[0] and resistance[0] == 10.0
    panel["high"][2, 0] = 10.2
    assert not _daily_context(panel)[0][0]


def test_breakout_needs_real_retest_and_volume_confirmation():
    close, low, volume = _minutes()
    assert _minute_confirmation(close, low, volume, 10, 0.2) == 1
    volume[53:56] = 20
    assert _minute_confirmation(close, low, volume, 10, 0.2) is None
    volume[53:56] = 10
    low[53:] = 10.02
    assert _minute_confirmation(close, low, volume, 10, 0.2) is None
    low[53] = 9.9
    assert _minute_confirmation(close, low, volume, 10, 0.2) is None


def test_session_rejects_stale_duplicate_and_missing_minutes():
    record = _record()
    assert _session(record, date(2021, 1, 5)) is None
    record["d"].append(record["d"][20])
    assert _session(record, DAY) is None
    record["d"] = record["d"][:-2]
    assert _session(record, DAY) is None


def test_frozen_day_is_independent_of_future_partitions_and_auction(tmp_path):
    panel = _panel()
    folder = tmp_path / "2021"
    folder.mkdir()
    today = folder / "hs_quant_base_20210104.json"
    record = _record()
    today.write_text(json.dumps({"000001": record}), encoding="utf-8")
    panel["minute_sha256"] = hashlib.sha256(today.read_bytes()).hexdigest()
    factor = create_factor({"minute_data_root": str(tmp_path)}, "test")
    result = factor.select(panel)
    assert list(result) == ["000001"]
    (folder / "hs_quant_base_20210105.json").write_bytes(b"future")
    assert factor.select(panel) == result
    record["d"].append(["20210104145700", 99, 99, 99, 99, 1000])
    today.write_text(json.dumps({"000001": record}), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        factor.select(panel)
    panel["minute_sha256"] = hashlib.sha256(today.read_bytes()).hexdigest()
    assert factor.select(panel) == result
    today.unlink()
    with pytest.raises(FileNotFoundError):
        factor.select(panel)


def test_support_requires_separate_traded_touches_and_recovery():
    close = np.full(236, 10.2)
    low = close - 0.01
    volume = np.ones(236)
    low[[15, 45]] = 10
    assert _support_confirmation(close, low, volume, 10, 1) is None
    close[30] = 10.4
    assert _support_confirmation(close, low, volume, 10, 1) == 1
    volume[45] = 0
    assert _support_confirmation(close, low, volume, 10, 1) is None
    volume[45] = 1
    low[46] = 9.7
    assert _support_confirmation(close, low, volume, 10, 1) is None


def test_support_uses_prior_levels_and_volume_only(tmp_path):
    panel = _panel()
    panel["high"][1:21] += 0.4
    panel["high"][5] = 10.8
    panel["volume"][0] = 0.7
    panel["low"][0] = 9.84
    panel["close"][0] = 9.98
    valid, levels, atr, scores = _support_context(panel)
    assert valid[0] and scores[0] > 0
    panel["high"][0] = 11
    assert _support_context(panel)[3][0] == scores[0]
    panel["volume"][0] = 1
    assert not _support_context(panel)[0][0]
    factor = create_factor({"minute_data_root": str(tmp_path), "mode": "support"}, "test")
    assert factor.context is _support_context
    assert factor.confirm is _support_confirmation


def test_strict_support_rejects_shallow_retests():
    close = np.full(236, 10.2)
    low = close - 0.01
    volume = np.ones(236)
    low[[15, 45]] = 10
    close[30] = 10.4
    assert _strict_support_confirmation(close, low, volume, 10, 1) is None
    low[45] = 10.01
    close[220:] = 10.3
    volume[45] = 0.5
    assert _strict_support_confirmation(close, low, volume, 10, 1) == 1


def test_ultra_support_requires_deeper_rebound():
    close = np.full(236, 10.2)
    low = close - 0.01
    volume = np.ones(236)
    low[[15, 45]] = 10
    close[30] = 10.4
    assert _ultra_support_confirmation(close, low, volume, 10, 1) is None


def test_mid_support_uses_registered_intermediate_context():
    panel = _panel()
    valid, support, atr, score = _mid_support_context(panel)
    assert support.shape == atr.shape == score.shape == valid.shape


def test_published_v036_thresholds(tmp_path, monkeypatch):
    from recall import recall_multitimeframe_breakout_retest as route

    params = {"minute_data_root": str(tmp_path), "mode": "support_v036"}
    factor = create_factor(params, "multitimeframe_support_retest_v036")
    assert factor.confirm is _strict_support_confirmation
    # First column passes. Each subsequent column fails one additional daily filter.
    close = np.full((21, 5), 100.0)
    close[20] = [95, 95, 95, 95, 97]
    high = np.full_like(close, 110.0)
    high[1:11, 3] = 109.0
    volume = np.full_like(close, 100.0)
    volume[0] = [65, 65, 66, 65, 65]
    support = np.array([97, 96, 97, 97, 97])
    monkeypatch.setattr(
        route,
        "_strict_support_context",
        lambda panel: (np.ones(5, bool), support, np.full(5, 10.0), np.ones(5)),
    )
    valid, *_ = factor.context(dict(close=close, high=high, volume=volume))
    assert valid.tolist() == [True, False, False, False, False]


def test_concurrent_support_counts_before_truncation(tmp_path, monkeypatch):
    from recall.recall_multitimeframe_breakout_retest import V036SupportRetestFactor

    monkeypatch.setattr(V036SupportRetestFactor, "_score", lambda self, panel: panel["raw"].copy())
    params = {"minute_data_root": str(tmp_path), "mode": "support_v038", "top_k": 1}
    factor = create_factor(params, "test")
    panel = dict(symbols=["000001", "000002"], eligible=np.ones(2, bool), raw=np.array([1, np.nan]))
    assert factor.select(panel) == {}
    panel["raw"][1] = 2
    assert factor.select(panel) == {"000002": 2}


def test_market_pullback_uses_eligible_breadth_and_prior_limit(tmp_path, monkeypatch):
    import recall.recall_multitimeframe_breakout_retest as route

    eligible = np.array([True, True, True, False])
    panel = dict(eligible=eligible, close=np.full((21, 4), 10.0), limit_up=np.zeros((21, 4), bool))
    panel["close"][0, :2] = 9.9
    monkeypatch.setattr(route, "_support_context", lambda p: (eligible, None, np.ones(4), None))
    factor = create_factor({"minute_data_root": str(tmp_path), "mode": "support_v05"}, "test")
    panel["limit_up"][0, 0] = True
    assert not factor.context(panel)[0].any()
    panel["limit_up"][20, 1] = True
    assert factor.context(panel)[0].tolist() == [False, True, False, False]
    panel["close"][0, 0] = 10
    assert not factor.context(panel)[0].any()
