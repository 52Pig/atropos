"""HKMA liquidity data audit, raw releases stored under research output only."""

import sys
import json
import time
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5566"
URL = "https://api.hkma.gov.hk/public/market-data-and-statistics/daily-monetary-statistics/daily-figures-interbank-liquidity"


def run():
    OUT.mkdir()
    rows = []
    info = {}
    for j in range(5):
        url = f"{URL}?pagesize=1000&offset={1000 * j}"
        with urlopen(url, timeout=12) as r:
            raw = r.read(8000000)
        f = OUT / f"{j}.json"
        f.write_bytes(raw)
        reply = json.loads(raw)
        assert reply["header"]["success"]
        part = reply["result"]["records"]
        log(url, len(part), part[0]["end_of_date"], part[-1]["end_of_date"])
        assert len(part) == 1000
        rows.extend(part)
        info[url] = src.sha(f)
        if part[-1]["end_of_date"] < "2015-10-01":
            break
        time.sleep(0.5)
    df = pd.DataFrame(rows).set_index("end_of_date")
    assert df.index.is_unique and df.index.is_monotonic_decreasing
    df = (
        df.sort_index()
        .loc[
            "2015-10-01":"2025-12-31",
            ["hibor_overnight", "hibor_fixing_1m", "opening_balance", "closing_balance"],
        ]
        .astype(float)
    )
    log(df.describe(), df.groupby(df.index.str[:4]).count())
    assert df.index[0] < "2015-11-01" and df.index[-1] >= "2025-12-30"
    df.to_csv(OUT / "hk.csv")
    for p in src.PERIODS:
        days = np.load(src.file(5518, p))["days"]
        dates = pd.to_datetime(days)
        idx = df.dropna().index
        obs = pd.to_datetime(idx)
        lag = dates - obs[obs.searchsorted(dates - pd.Timedelta(days=7), side="right") - 1]
        log(p, lag.min(), lag.max(), len(dates))
        assert lag.min().days >= 7
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(sources=info, digest=src.sha(OUT / "hk.csv"), script=src.sha(Path(__file__)))
        )
    )


if __name__ == "__main__":
    log(sys.argv)
    run()
