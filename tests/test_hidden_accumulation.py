import math

from recall.recall_hidden_accumulation import compute_scores


def _history():
    return [
        {
            "valid": True,
            "total_amount": 100.0 + index,
            "weighted_abs_return": 0.01 + index * 1e-5,
            "price_range": 0.03,
        }
        for index in range(20)
    ]


def test_scores_return_nan_without_history():
    result = compute_scores([], {"valid": False})

    assert all(math.isnan(value) for value in result.values())


def test_scores_produce_all_routes_for_valid_features():
    current = {
        "valid": True,
        "total_amount": 250.0,
        "weighted_abs_return": 0.005,
        "price_range": 0.03,
        "session_return": 0.01,
        "down_share": 0.4,
        "close_position": 0.8,
    }

    result = compute_scores(_history(), current)

    assert all(math.isfinite(value) for value in result.values())
    assert result["r02_hidden_accumulation"] > result["r02_activity_control"]
