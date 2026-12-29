"""The shared v2 universe is observable at T, while supervision is not."""

import numpy as np
import pandas as pd

from backtest.recall_pipeline.evaluation_v2 import _day, _execution_states


def test_v2_asof_columns_ignore_future_and_labels_respond():
    dates = pd.bdate_range("2025-03-03", periods=27).strftime("%Y-%m-%d").tolist()
    symbols = np.array(["000001", "000002"])
    codes = np.tile(symbols.astype(int), (len(dates), 1))
    raw = np.tile([10.0, 10, 10, 10, 100, 1000, 1, 10], (len(dates), 2, 1))
    t = 19

    def replay(n):
        market = (
            dates[:n],
            symbols,
            codes[:n],
            raw[:n],
            np.zeros_like(codes[:n]),
            np.full_like(codes[:n], 30),
            {},
        )
        states = _execution_states(*market, lambda: None)
        return _day(t, market, states, 20, 20)[0]

    original = replay(len(dates))
    raw[t + 1 :, :, 5] *= 100
    raw[t + 5, 0, :4] = 10.5
    raw[t + 1, 1, 4] = 0
    changed = replay(len(dates))
    truncated = replay(t + 1)
    cols = ["symbol", "security_id", "signal_date", "signal_close", "adv20"]
    for result in (changed, truncated):
        pd.testing.assert_frame_equal(original[cols], result[cols], check_exact=True)
    assert original.recall_target.tolist() == ["false", "false"]
    assert changed.recall_target.tolist() == ["true", "false"]
    assert changed.rank_target.tolist() == ["true", "false"]
    assert truncated.recall_target.tolist() == ["", ""]
