from datetime import date, timedelta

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


def _write_vectors(path):
    with path.open("w", encoding="utf-8", newline="") as stream:
        stream.write("3\t3\n")
        stream.write("000001.SZ\t1 0 0\n")
        stream.write("000002.SZ\t0.99 0.1 0\n")
        stream.write("000003.SZ\t0 1 0\n")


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

    try:
        R24Word2Vec(str(vector_path))
    except ValueError as error:
        assert "Invalid" in str(error)
    else:
        raise AssertionError("expected invalid vector dimension")
