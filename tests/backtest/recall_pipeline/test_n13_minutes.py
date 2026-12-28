import json

import numpy as np
import pytest

from backtest.recall_pipeline.n13_minutes import SLOTS, extract, patterns


def test_minute_cutoff_and_dates():
    day = "20230103"
    info = dict(
        trade_date=day, adjustment_basis_uses_future_actions=False, feature_cutoff="after_close"
    )
    rows = [[day + s + "00", 10, 10, 10, 10, 1, 1] for s in SLOTS]

    def run():
        return extract(json.dumps({"000001": {"i": info, "d": rows}}).encode(), day, {"000001": 2})[
            1
        ]

    x = run()
    assert x.shape == (1, 14)
    assert not patterns(x)["late rise"][0]
    rows.extend(
        [[day + "145700", 1, 200, 200, 1, 100, 100], ["20230104093100", 1, 300, 300, 1, 100, 100]]
    )
    np.testing.assert_array_equal(run(), x)
    rows[235][2] = 10.1
    assert patterns(run())["late rise"][0]
    rows[10][0] = "20230104094100"
    with pytest.raises(ValueError):
        run()
    rows[10][0] = day + "094100"
    info["adjustment_basis_uses_future_actions"] = True
    with pytest.raises(ValueError):
        run()
