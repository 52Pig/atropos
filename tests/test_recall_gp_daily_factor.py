from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np

from market_data.schema import Bar
from recall.recall_gp_daily_factor import GPDailyFactor
from backtest.recall_pipeline.factors import build_factors


class DailySource:
    def __init__(self, sessions, symbols):
        self.sessions = sessions
        self.symbols = symbols
        self.bars = {}

    def get_trading_days(self, start, end):
        return [day for day in self.sessions if start <= day <= end]

    def get_universe(self, day):
        return list(self.symbols)

    def get_bars(self, symbols, start, end):
        return {
            symbol: [
                self.bars[(symbol, day)]
                for day in self.sessions
                if start <= day <= end and (symbol, day) in self.bars
            ]
            for symbol in symbols
            if any((symbol, day) in self.bars for day in self.sessions if start <= day <= end)
        }


def _source(session_count=22):
    sessions = [date(2020, 1, 1) + timedelta(days=index) for index in range(session_count)]
    symbols = ["000001", "000002", "000003", "000300"]
    source = DailySource(sessions, symbols)
    for index, day in enumerate(sessions):
        for symbol_index, symbol in enumerate(symbols):
            close = 10.0 + symbol_index + index * (0.01 + symbol_index * 0.005)
            low = close * (0.98 - symbol_index * 0.002)
            high = close * (1.02 + symbol_index * 0.001)
            source.bars[(symbol, day)] = Bar(
                symbol=symbol,
                date=day,
                open=close,
                high=high,
                low=low,
                close=close,
                volume=1000,
                amount=float((symbol_index + 1) * 1000),
            )
    return source


def test_f010_matches_relative_price_term_and_cross_sectional_rank_dispersion():
    source = _source()
    day = source.sessions[-1]
    factor = GPDailyFactor("F010", "r22_v03_f010_percentile")

    scores = factor.compute(["000001", "000002"], day, source)

    assert set(scores) == {"000001", "000002"}
    for symbol in scores:
        current = source.bars[(symbol, day)]
        previous = source.bars[(symbol, source.sessions[-2])]
        ranks = []
        for session in source.sessions[-15:]:
            values = [
                source.bars[(member, session)].high
                for member in source.symbols
                if member != "000300"
            ]
            ranks.append((values.index(source.bars[(symbol, session)].high) + 1) / len(values))
        expected = min(current.high / current.close, previous.high / previous.close) - np.std(
            ranks, ddof=1
        )
        assert scores[symbol] == expected


def test_f008_reverses_the_research_ascending_score_for_high_score_selection():
    source = _source()
    day = source.sessions[-1]
    factor = GPDailyFactor("F008", "r22_v03_f008_reverse")

    scores = factor.compute(["000001", "000002"], day, source)

    assert set(scores) == {"000001", "000002"}
    assert scores["000001"] > scores["000002"]
    current_amount_ranks = {"000001": 1 / 3, "000002": 2 / 3, "000003": 1.0}
    for symbol in scores:
        returns = []
        for end_index in range(len(source.sessions) - 20, len(source.sessions)):
            current = source.bars[(symbol, source.sessions[end_index])].low
            prior = source.bars[(symbol, source.sessions[end_index - 2])].low
            returns.append(current / prior - 1)
        expected = -current_amount_ranks[symbol] * min(returns)
        assert scores[symbol] == expected


def test_missing_history_is_not_filled_and_output_is_limited_to_current_universe():
    source = _source()
    day = source.sessions[-1]
    del source.bars[("000001", source.sessions[3])]
    factor = GPDailyFactor("F008", "r22_v03_f008_reverse")

    scores = factor.compute(["000001", "000002"], day, source)

    assert set(scores) == {"000002"}


def test_f008_requires_full_22_session_window():
    source = _source(session_count=21)
    factor = GPDailyFactor("F008", "r22_v03_f008_reverse")

    assert factor.compute(source.symbols, source.sessions[-1], source) == {}


def test_example_configuration_registers_both_routes_as_published():
    config_path = Path(__file__).parents[1] / "config" / "recall_pipeline.example.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    specifications = config["recall_pipeline"]["factors"]
    r22_specs = [item for item in specifications if item["name"].startswith("r22_")]

    factors = build_factors(r22_specs)

    assert [factor.name for factor in factors] == [
        "r22_v03_f010_percentile",
        "r22_v03_f008_reverse",
    ]
    assert all(item["recall_published"] is True for item in r22_specs)
    assert all(item["version"] == "1.0.0" for item in r22_specs)
