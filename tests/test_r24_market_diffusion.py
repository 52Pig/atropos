import json
from dataclasses import replace
from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from backtest.recall_pipeline.r24_diffusion_audit import audit_market_diffusion
from market_data.schema import Bar
from recall.recall_r24_market_diffusion import R24MarketDiffusion
from recall.recall_r24_word2vec import _sha256


class Market:
    def __init__(self):
        days = [date(2025, 12, 1) + timedelta(days=i) for i in range(35)]
        self.days = [d for d in days if d.weekday() < 5]
        self.signal = self.days[-2]
        self.symbols = [f"{i + 1:06d}" for i in range(20)]
        self.bars = {
            s: [
                Bar(
                    s,
                    d,
                    10,
                    11,
                    9,
                    (10.3 if i < 7 else 10.08) if d == self.signal else 10,
                    100,
                    100,
                )
                for d in self.days
            ]
            for i, s in enumerate(self.symbols)
        }
        self.missing_shares = set()

    def get_trading_days(self, start, end):
        return [d for d in self.days if start <= d <= end]

    def get_universe(self, day):
        return self.symbols

    def get_bars(self, symbols, start, end):
        return {s: [b for b in self.bars[s] if start <= b.date <= end] for s in symbols}

    def get_sector(self, symbol, day):
        return "A"

    def get_listing_date(self, symbol):
        return date(2020, 1, 1)

    def get_delisting_date(self, symbol):
        return None

    def get_is_st(self, symbol, day):
        return False

    def get_is_suspended(self, symbol, day):
        return False

    def get_fundamentals(self, symbols, day, fields):
        return {s: {"float_shares": 1000} for s in symbols if (s, day) not in self.missing_shares}


def _write_snapshot(root, market, training_end="2025-12-31"):
    path = root / "2026Q1"
    path.mkdir(exist_ok=True)
    vectors = path / "stock_vectors.tsv"
    vectors.write_text(
        f"{len(market.symbols)}\t2\n" + "".join(f"{s}.SZ\t1 0\n" for s in market.symbols),
        encoding="utf-8",
    )
    vocab = path / "vocabulary.json"
    vocab.write_text(json.dumps([f"{s}.SZ" for s in market.symbols]), encoding="utf-8")
    release = path / "release_manifest.json"
    release.write_text(
        json.dumps(
            {
                "model_version": "test-q1",
                "dimensions": 2,
                "training_start": "2021-01-01",
                "training_end": training_end,
                "dataset_fingerprint": "test-corpus",
                "vector_sha256": _sha256(vectors),
                "vocabulary_sha256": _sha256(vocab),
            }
        ),
        encoding="utf-8",
    )
    return vectors


@pytest.mark.parametrize("trigger", ["industry_diffusion", "strength_divergence"])
def test_group_retrieval_and_future_bar_isolation(tmp_path, trigger):
    source = Market()
    _write_snapshot(tmp_path, source)
    factor = R24MarketDiffusion("test", trigger, tmp_path)
    scores = factor.compute(list(reversed(source.symbols)), source.signal, source)
    assert len(scores) == (15 if trigger == "industry_diffusion" else 13)
    diag = factor.last_diagnostics
    assert diag["raw_seeds"] == source.symbols[:5]
    assert all(len(matches) == 5 for matches in diag["supports"].values())
    assert not (set(scores) & set(diag["raw_seeds"]))
    for bars in source.bars.values():
        bars[-1] = replace(bars[-1], close=999, amount=9999)
    assert factor.compute(source.symbols, source.signal, source) == scores
    assert factor.last_diagnostics == diag


def test_quarterly_snapshot_fails_closed(tmp_path):
    source = Market()
    factor = R24MarketDiffusion("test", "industry_diffusion", tmp_path)
    with pytest.raises(FileNotFoundError, match="Missing quarterly"):
        factor.compute(source.symbols, source.signal, source)
    _write_snapshot(tmp_path, source, training_end="2026-01-02")
    with pytest.raises(ValueError, match="Invalid quarterly"):
        factor.compute(source.symbols, source.signal, source)
    vectors = _write_snapshot(tmp_path, source)
    # Keep the TSV parseable while changing its content fingerprint.
    vectors.write_text(vectors.read_text(encoding="utf-8").rstrip() + " \n", encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint or schema mismatch"):
        factor.compute(source.symbols, source.signal, source)


def test_trading_structure_requires_pit_float_shares(tmp_path):
    source = Market()
    _write_snapshot(tmp_path, source)
    for symbol in source.symbols[:2]:
        source.bars[symbol][-2] = replace(
            source.bars[symbol][-2], close=10.8, volume=150, amount=150
        )
    factor = R24MarketDiffusion("test", "trading_structure", tmp_path)
    assert len(factor.compute(source.symbols, source.signal, source)) == 18
    assert factor.last_diagnostics["raw_seeds"] == source.symbols[:2]
    source.missing_shares.add((source.symbols[0], source.days[-4]))
    assert factor.compute(source.symbols, source.signal, source) == {}
    assert factor.last_diagnostics["rejected"]["missing_float_shares_or_previous_clv"] == 1


def test_label_free_audit_writes_route_and_daily_fingerprints(tmp_path):
    source = Market()
    _write_snapshot(tmp_path, source)
    routes = [
        {
            "script": "recall_r24_market_diffusion",
            "name": "D1",
            "params": {
                "trigger": "industry_diffusion",
                "vector_root": str(tmp_path),
            },
        }
    ]
    factor = R24MarketDiffusion("D1", "industry_diffusion", tmp_path)
    runner = SimpleNamespace(
        _build_factors=lambda: [factor],
        _signal_dates=lambda: [source.signal],
        _get_memory_source=lambda _: source,
        run_root=tmp_path,
        run_id="test",
        data_fingerprint="data",
        code_fingerprint="code",
        config=SimpleNamespace(factors=routes, backtest=SimpleNamespace(benchmark="000300")),
    )
    result = audit_market_diffusion(runner)
    report = json.loads((tmp_path / "r24_audit" / "manifest.json").read_text(encoding="utf-8"))
    assert result["signal_days"] == 1
    assert len(report["snapshots"]) == 3
    daily_path = next(iter(report["outputs"]))
    assert report["outputs"][daily_path] == _sha256(tmp_path / "r24_audit" / daily_path)
    assert report["summary"]["D1"]["2026"]["seed_day_fraction"] == 1.0
