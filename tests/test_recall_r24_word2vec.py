import json
from datetime import date, timedelta

import pytest

from market_data.schema import Bar
from recall.recall_r24_word2vec import R24Word2Vec


class FakeSource:
    def __init__(self, bars):
        self.bars = bars

    def get_trading_days(self, start, end):
        return sorted(
            {
                bar.date
                for values in self.bars.values()
                for bar in values
                if start <= bar.date <= end
            }
        )

    def get_bars(self, symbols, start, end):
        return {
            symbol: [bar for bar in self.bars.get(symbol, []) if start <= bar.date <= end]
            for symbol in symbols
        }

    def get_is_st(self, symbol, day):
        return False

    def get_listing_date(self, symbol):
        return None

    def get_delisting_date(self, symbol):
        return None

    def get_is_suspended(self, symbol, day):
        return False

    def get_is_resumption(self, symbol, day):
        return False


def _write_vectors(path):
    with path.open("w", encoding="utf-8", newline="") as stream:
        stream.write("3\t3\n")
        stream.write("000001.SZ\t1 0 0\n")
        stream.write("000002.SZ\t0.99 0.1 0\n")
        stream.write("000003.SZ\t0 1 0\n")
    path.with_name("vocabulary.json").write_text(
        json.dumps(["000001.SZ", "000002.SZ", "000003.SZ"]), encoding="utf-8"
    )
    path.with_name("release_manifest.json").write_text(
        json.dumps(
            {
                "model_version": "test-word2vec",
                "dimensions": 3,
                "training_start": "2000-01-01",
                "training_end": "2025-12-31",
                "dataset_fingerprint": "dataset-test",
                "release_status": "approved",
            }
        ),
        encoding="utf-8",
    )


def _bars(symbol, close_values, amount=100.0):
    start = date(2026, 1, 2)
    return [
        Bar(symbol, start + timedelta(days=index), value, value, value, value, 1, amount)
        for index, value in enumerate(close_values)
    ]


def test_word2vec_allows_single_valid_trigger_and_ranks_candidates(tmp_path):
    vector_path = tmp_path / "stock_vectors.tsv"
    _write_vectors(vector_path)
    bars = {
        "000001.SZ": _bars("000001.SZ", [10.0] * 22),
        "000002.SZ": _bars("000002.SZ", [10.0] * 22),
        "000003.SZ": _bars("000003.SZ", [10.0] * 22),
    }
    source = FakeSource(bars)
    factor = R24Word2Vec(str(vector_path), trigger_version="abnormal_amount")
    factor._trigger_symbols = lambda universe, signal_date, data_source: (
        ["000001.SZ"],
        {"trigger_date": "2026-01-23", "trigger_count_raw": 1},
    )
    scores = factor.compute(list(bars), date(2026, 1, 25), source)

    assert factor.last_diagnostics["single_trigger"] is True
    assert set(scores) == {"000002.SZ", "000003.SZ"}


def test_word2vec_rejects_bad_vector_dimension(tmp_path):
    vector_path = tmp_path / "stock_vectors.tsv"
    vector_path.write_text("2\t3\n000001.SZ\t1 0\n", encoding="utf-8")
    vector_path.with_name("vocabulary.json").write_text(json.dumps(["000001.SZ"]), encoding="utf-8")
    vector_path.with_name("release_manifest.json").write_text(
        json.dumps(
            {
                "model_version": "test-word2vec",
                "dimensions": 3,
                "training_start": "2000-01-01",
                "training_end": "2025-12-31",
                "dataset_fingerprint": "dataset-test",
                "release_status": "approved",
            }
        ),
        encoding="utf-8",
    )

    try:
        R24Word2Vec(str(vector_path))
    except ValueError as error:
        assert "Invalid" in str(error)
    else:
        raise AssertionError("expected invalid vector dimension")


def test_limit_up_uses_strict_tick_rounded_price_and_calendar(tmp_path):
    vector_path = tmp_path / "stock_vectors.tsv"
    _write_vectors(vector_path)
    sessions = []
    day = date(2026, 1, 2)
    while len(sessions) < 21:
        if day.weekday() < 5:
            sessions.append(day)
        day += timedelta(days=1)
    bars = {
        "000001.SZ": [
            Bar("000001.SZ", current, 10.0, 10.0, 10.0, 11.0 if index == 20 else 10.0, 1, 100.0)
            for index, current in enumerate(sessions)
        ]
    }
    source = FakeSource(bars)
    source.get_trading_days = lambda start, end: sessions
    factor = R24Word2Vec(str(vector_path), trigger_version="limit_up_close")

    selected, diagnostics = factor._trigger_symbols(
        ["000001.SZ"], sessions[-1] + timedelta(days=1), source
    )

    assert selected == ["000001.SZ"]
    assert diagnostics["trigger_date"] == sessions[-1].isoformat()


def test_missing_calendar_session_and_suspension_are_rejected(tmp_path):
    vector_path = tmp_path / "stock_vectors.tsv"
    _write_vectors(vector_path)
    sessions = []
    day = date(2026, 1, 2)
    while len(sessions) < 21:
        if day.weekday() < 5:
            sessions.append(day)
        day += timedelta(days=1)
    bars = {
        "000001.SZ": [Bar("000001.SZ", current, 10, 10, 10, 10, 1, 100) for current in sessions]
    }
    source = FakeSource(bars)
    source.get_trading_days = lambda start, end: sessions
    source.get_is_suspended = lambda symbol, current: current == sessions[5]
    factor = R24Word2Vec(str(vector_path), trigger_version="abnormal_amount")
    selected, diagnostics = factor._trigger_symbols(
        ["000001.SZ"], sessions[-1] + timedelta(days=1), source
    )

    assert selected == []
    assert diagnostics["rejection_reasons"]["000001.SZ"] == "suspended_in_trigger_window"

    bars["000001.SZ"].pop(5)
    source.get_is_suspended = lambda symbol, current: False
    factor._bar_cache_loaded = False
    selected, diagnostics = factor._trigger_symbols(
        ["000001.SZ"], sessions[-1] + timedelta(days=1), source
    )

    assert selected == []
    assert diagnostics["rejection_reasons"]["000001.SZ"] == "missing_or_extra_trading_session"


def test_missing_pit_calendar_does_not_fallback_to_weekend(tmp_path):
    vector_path = tmp_path / "stock_vectors.tsv"
    _write_vectors(vector_path)
    source = FakeSource({})
    source.get_trading_days = lambda start, end: []
    factor = R24Word2Vec(str(vector_path), trigger_version="limit_up_close")

    selected, diagnostics = factor._trigger_symbols([], date(2026, 2, 16), source)

    assert selected == []
    assert diagnostics["reason"] == "no_previous_session"


def test_persistent_strength_uses_st_five_percent_limit(tmp_path):
    vector_path = tmp_path / "stock_vectors.tsv"
    _write_vectors(vector_path)
    sessions = [date(2026, 1, 5) + timedelta(days=index) for index in range(4)]
    rows = {
        "000001.SZ": [
            Bar("000001.SZ", day, 10, 10, 9.5 if index == 3 else 10, 10 + index, 1, 100)
            for index, day in enumerate(sessions)
        ]
    }
    source = FakeSource(rows)
    source.get_is_st = lambda symbol, day: day == sessions[-2]
    assert R24Word2Vec._persistent(rows, sessions[-1], source) == []


def test_price_triggers_use_adjusted_close_for_corporate_actions(tmp_path):
    vector_path = tmp_path / "stock_vectors.tsv"
    _write_vectors(vector_path)
    sessions = [date(2026, 1, 5) + timedelta(days=index) for index in range(22)]
    rows = {
        "000001.SZ": [
            Bar(
                "000001.SZ",
                day,
                9,
                9,
                9,
                9 if index < 21 else 5,
                1,
                200 if index == 21 else 100,
                adj_factor=1 if index < 21 else 2,
            )
            for index, day in enumerate(sessions)
        ]
    }
    source = FakeSource(rows)
    assert R24Word2Vec._persistent(rows, sessions[-1], source) == ["000001.SZ"]
    assert R24Word2Vec._abnormal_amount(rows) == ["000001.SZ"]
    assert R24Word2Vec._volume_breakout(rows) == ["000001.SZ"]


def test_listing_initial_period_and_resumption_are_rejected(tmp_path):
    vector_path = tmp_path / "stock_vectors.tsv"
    _write_vectors(vector_path)
    sessions = []
    day = date(2026, 1, 2)
    while len(sessions) < 21:
        if day.weekday() < 5:
            sessions.append(day)
        day += timedelta(days=1)
    bars = {
        "000001.SZ": [Bar("000001.SZ", current, 10, 10, 10, 10, 1, 100) for current in sessions]
    }
    source = FakeSource(bars)
    source.get_trading_days = lambda start, end: sessions
    source.get_listing_date = lambda symbol: sessions[-10]
    factor = R24Word2Vec(str(vector_path), trigger_version="limit_up_close")
    selected, diagnostics = factor._trigger_symbols(
        ["000001.SZ"], sessions[-1] + timedelta(days=1), source
    )
    assert selected == []
    assert diagnostics["rejection_reasons"]["000001.SZ"] == "listed_after_window_start"

    source.get_listing_date = lambda symbol: None
    source.get_is_resumption = lambda symbol, day: day == sessions[-1]
    selected, diagnostics = factor._trigger_symbols(
        ["000001.SZ"], sessions[-1] + timedelta(days=1), source
    )
    assert selected == []
    assert diagnostics["rejection_reasons"]["000001.SZ"] == "resumption_on_trigger_date"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("dimensions", 99, "dimensions"),
        ("dataset_fingerprint", "", "dataset_fingerprint"),
        ("release_status", "pending", "accepted or approved"),
    ],
)
def test_release_manifest_requires_approved_consistent_metadata(tmp_path, field, value, message):
    vector_path = tmp_path / "stock_vectors.tsv"
    _write_vectors(vector_path)
    manifest_path = vector_path.with_name("release_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[field] = value
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    if field == "dimensions":
        with pytest.raises(ValueError, match=message):
            R24Word2Vec(str(vector_path))
    else:
        factor = R24Word2Vec(str(vector_path))
        assert any(message in warning or field in warning for warning in factor.release_warnings)
