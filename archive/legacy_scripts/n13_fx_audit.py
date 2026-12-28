"""ECB dated reference rates, strictly earlier than each A-share session."""

import json
import os
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src

OUT = src.ROOT / "independent500_5531"
COLUMNS = "CNY USD GBP AUD KRW JPY".split()
URL = "https://www.ecb.europa.eu/stats/"


def align(frame, days):
    t = pd.to_datetime(days)
    ix = frame.index.searchsorted(t, side="left") - 1
    assert (ix >= 0).all()
    chosen = frame.iloc[ix].copy()
    age = (t - chosen.index).days
    assert (age >= 1).all() and (age <= 7).all()
    chosen.insert(0, "used", chosen.index.strftime("%Y-%m-%d"))
    chosen.insert(0, "day", days)
    chosen["age"] = age
    return chosen.reset_index(drop=True)


if __name__ == "__main__":
    print(os.getpid(), sys.argv, time.ctime(), flush=True)
    f = OUT / "hist.zip"
    page = OUT / "schedule.html"
    assert "16:00 CET" in page.read_text(encoding="utf8")
    with zipfile.ZipFile(f) as z:
        assert z.namelist() == ["eurofxref-hist.csv"] and z.testzip() is None
    data = (
        pd.read_csv(f, index_col="Date", parse_dates=["Date"])[COLUMNS]
        .sort_index()
        .loc["2015":"2025"]
    )
    assert data.index.is_unique and np.isfinite(data.values).all() and (data.values > 0).all()
    plan = dict(
        source=URL + "eurofxref/eurofxref-hist.zip",
        schedule=URL + "policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html",
        zip=src.sha(f),
        page=src.sha(page),
        script=src.sha(Path(__file__)),
        files={},
    )
    for p in src.PERIODS:
        dates = src.file(5518, p)
        assert src.sha(dates) == dates.with_suffix(".sha").read_text()
        days = np.load(dates)["days"]
        assert (days[1:] > days[:-1]).all()
        chosen = align(data, days)
        for i in (0, 20, len(days) // 2, len(days) - 1):
            prefix = data[data.index < pd.Timestamp(days[i])]
            pd.testing.assert_frame_equal(chosen.iloc[: i + 1], align(prefix, days[: i + 1]))
        out = OUT / f"{p}.csv"
        chosen.to_csv(out, index=False)
        plan["files"][p] = src.sha(out)
        print(
            p,
            len(days),
            chosen.age.value_counts().to_dict(),
            "repeated",
            chosen.used.duplicated().sum(),
            flush=True,
        )
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2))
