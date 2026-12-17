from datetime import datetime, timedelta

import numpy as np

from backtest.recall_pipeline.sell_pressure_gate_evaluation import _read_label_days
from recall.recall_sell_pressure import (
    DayMetrics,
    MID_WINDOWS,
    WindowMetrics,
    build_day_metrics,
    compute_stages,
    historical_baselines,
)
from backtest.recall_pipeline.sell_pressure_research import _has_st_prefix, _limit_down_cents
from execution.market_rules import daily_limit_cents, price_limit_ratio


def _minute_rows(day="20250102"):
    slots = []
    for start, end in (("0931", "1130"), ("1301", "1500")):
        current = datetime.strptime(day + start, "%Y%m%d%H%M")
        end_time = datetime.strptime(day + end, "%Y%m%d%H%M")
        while current <= end_time:
            close = 100.0
            if current.strftime("%H%M") == "1025":
                close = 99.0
            if "1451" <= current.strftime("%H%M") <= "1456":
                close = 90.0
                high = low = 90.0
            else:
                high = max(100.0, close)
                low = min(100.0, close)
            slots.append([current.strftime("%Y%m%d%H%M%S"), close, close, high, low, 100.0, 100.0])
            current += timedelta(minutes=1)
    return slots


def _metrics(rows, minimum=40):
    return build_day_metrics(
        rows,
        official_high=100.0,
        official_low=90.0,
        official_close=95.0,
        lower_limit=90.0,
        minimum_q_returns=minimum,
    )


def test_q_requires_40_nonzero_amount_return_observations():
    rows = _minute_rows()
    metrics = _metrics(rows)
    assert metrics.early.complete
    assert metrics.early.valid_returns == 54
    assert metrics.early.q > 0

    for row in rows[1:16]:
        row[6] = 0.0
    metrics = _metrics(rows)
    assert metrics.early.valid_returns == 39
    assert metrics.early.q is None


def test_missing_minute_is_not_treated_as_zero_turnover():
    rows = _minute_rows()
    rows = [row for row in rows if row[0][8:12] != "1000"]
    metrics = _metrics(rows)
    assert not metrics.early.complete
    assert metrics.early.q is None


def test_limit_down_diagnostic_allows_nonzero_turnover():
    metrics = _metrics(_minute_rows())
    assert metrics.limit_down is True
    assert metrics.limit_down_amount == 600.0


def test_afternoon_mid_window_starts_at_1301():
    assert MID_WINDOWS == (("1026", "1130"), ("1301", "1400"))


def test_rule_derived_limit_matches_shared_execution_rule():
    symbol = "300001"
    trade_day = datetime(2025, 1, 2).date()
    prior_close = 10.03
    result, source = _limit_down_cents(symbol, trade_day, "Example", prior_close, 100, {})
    reference_cents = round(prior_close * 100)
    _, expected = daily_limit_cents(
        np.array([reference_cents], dtype="int64"),
        np.array([round(price_limit_ratio(symbol, trade_day) * 100)]),
        np.array([False]),
    )
    assert source == "rule_derived_from_t_minus_1_close"
    assert result == int(expected[0]) / 100.0
    assert _has_st_prefix("ST Example")
    assert _has_st_prefix("*ST Example")
    assert not _has_st_prefix("Test Holdings")


def test_historical_baseline_uses_only_the_prior_20_rows():
    past = [
        {
            "q_early": 0.01,
            "q_tail": 0.02,
            "amount_early": 100.0,
            "amount_tail": 200.0,
        }
        for _ in range(20)
    ]
    baseline = historical_baselines(past)
    day = _metrics(_minute_rows())
    before = compute_stages(day, baseline, True)

    future = {"q_early": 1000.0, "q_tail": 1000.0, "amount_early": 1.0, "amount_tail": 1.0}
    mutated_dataset = past + [future]
    same_prior_baseline = historical_baselines(mutated_dataset[:20])
    after = compute_stages(day, same_prior_baseline, True)

    assert before == after


def test_g2_ranks_by_continuous_decay_without_e_or_l_hard_gates():
    day = DayMetrics(
        early_return=-0.01,
        early=WindowMetrics(True, 100.0, 0.014, 54),
        tail=WindowMetrics(True, 80.0, 0.007, 54),
        mid_complete=True,
        mid_continuation_return=0.0,
        tail_return=0.0,
        close_position=0.5,
        limit_down=False,
        limit_down_amount=0.0,
    )
    baselines = {
        "q_early": 0.01,
        "q_tail": 0.01,
        "amount_early": 100.0,
        "amount_tail": 100.0,
    }

    result = compute_stages(day, baselines, True)

    assert result["features"]["E"] == 1.4
    assert result["features"]["L"] == 0.7
    assert result["stages"]["G2"] == {"eligible": True, "score": 0.5}
    assert result["stages"]["G3"]["eligible"] is False


def test_gate_evaluation_reads_only_requested_label_dates(tmp_path):
    labels = tmp_path / "202102.csv"
    labels.write_text(
        "signal_date,symbol,label_status\n2021-02-01,000001,valid\n2021-02-02,000002,valid\n",
        encoding="utf-8",
    )

    result = _read_label_days(labels, {"2021-02-02"})

    assert set(result) == {"2021-02-02"}
    assert result["2021-02-02"][0]["symbol"] == "000002"
