from __future__ import annotations

import math

from recall.recall_volatility_expansion import (
    MIN_COMPLETE_SLOTS,
    MIN_VALID_RETURNS,
    compute_current_features,
    compute_expansion_scores,
)


def _rows(day: str, missing: set[str] | None = None) -> list[list]:
    missing = missing or set()
    rows = []
    slots = []
    for hour, minute in [(9, 31 + i) for i in range(120)]:
        if minute >= 60:
            hour += minute // 60
            minute %= 60
        slots.append(f"{hour:02d}{minute:02d}")
    slots = [f"{9 + (31 + i) // 60:02d}{(31 + i) % 60:02d}" for i in range(120)]
    slots += [f"{13 + (1 + i) // 60:02d}{(1 + i) % 60:02d}" for i in range(116)]
    for index, slot in enumerate(slots):
        if slot in missing:
            continue
        price = 10.0 + index * 0.001
        rows.append([f"{day}{slot}00", price, price, price, price, 100, 1000])
    return rows


def test_complete_slot_and_return_boundaries():
    day = "20261219"
    missing = {"0931"}
    result = compute_current_features(_rows(day, missing), signal_date=day)
    assert result is not None
    assert result["valid"]
    assert result["complete_slot_count"] == 235
    assert result["valid_return_count"] >= MIN_VALID_RETURNS
    too_many = {"0931"}
    too_many.update({f"10{i:02d}" for i in range(0, 12)})
    rejected = compute_current_features(_rows(day, too_many), signal_date=day)
    assert rejected["complete_slot_count"] < MIN_COMPLETE_SLOTS
    assert rejected["reject_reason"] == "incomplete_or_duplicate_minutes"


def test_expansion_requires_all_recent_five_days_and_uses_history_only():
    history = [{"rv": 0.01, "amount": 100.0} for _ in range(20)]
    current = {"valid": True, "rv": 0.03}
    scores = compute_expansion_scores(history, current)
    assert math.isfinite(scores["r19_expansion_rank"])
    history[-1] = {"rv": math.nan, "amount": 100.0}
    scores = compute_expansion_scores(history, current)
    assert math.isnan(scores["r19_expansion_rank"])


def test_yesterday_low_state_has_stricter_registered_thresholds():
    history = [{"rv": 0.01, "amount": 100.0} for _ in range(19)]
    history.append({"rv": 0.008, "amount": 100.0})
    scores = compute_expansion_scores(history, {"valid": True, "rv": 0.03})
    assert math.isfinite(scores["r19_expansion_yesterday"])
    assert math.isfinite(scores["r19_expansion_yesterday_090"])
    assert math.isnan(scores["r19_expansion_yesterday_075"])

    history[-1] = {"rv": 0.007, "amount": 100.0}
    scores = compute_expansion_scores(history, {"valid": True, "rv": 0.03})
    assert math.isfinite(scores["r19_expansion_yesterday_075"])


def test_small_denominator_is_rejected():
    history = [{"rv": 0.00001, "amount": 100.0} for _ in range(20)]
    scores = compute_expansion_scores(history, {"valid": True, "rv": 0.01})
    assert all(math.isnan(value) for value in scores.values())


def test_zero_current_volatility_is_rejected():
    history = [{"rv": 0.01, "amount": 100.0} for _ in range(20)]
    scores = compute_expansion_scores(history, {"valid": True, "rv": 0.0})
    assert all(math.isnan(value) for value in scores.values())
