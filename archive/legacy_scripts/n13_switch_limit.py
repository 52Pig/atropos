import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5600"
BATCH = [5590, 5592, 5593, 5595, 5596, 5597, 5599]


def check(p):
    tables = []
    main = []
    for k in BATCH:
        f = src.file(k, p)
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        z = np.load(f)
        cfg = src.read(f.parent / "plan.json")
        df = pd.read_csv(f.parent / f"{p}_daily.csv", dtype={"day": str})
        np.testing.assert_equal(df.day.to_numpy(), z["days"])
        if not tables:
            anchor = df[["day", "miss", "control"]]
            assert anchor.miss.min() > 0
        else:
            pd.testing.assert_frame_equal(anchor, df[["day", "miss", "control"]])
        t = df[[n + "_500" for n in cfg["names"]]].add_prefix(str(k) + "_")
        assert t.notna().all().all()
        tables.append(t)
        main.append(t[str(k) + "_" + cfg["primary"] + "_500"])
    all_scores = pd.concat([anchor.control, *tables], axis=1)
    daily = anchor.copy()
    daily["main_upper"] = pd.concat([anchor.control, *main], axis=1).max(axis=1)
    daily["all_upper"] = all_scores.max(axis=1)
    daily["annual_upper"] = all_scores.groupby(anchor.day.str[:4]).transform("mean").max(axis=1)
    daily.to_csv(OUT / f"{p}.csv", index=False)
    log(p, daily.mean(numeric_only=True), daily.groupby(daily.day.str[:4]).mean(numeric_only=True))


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                script=src.sha(Path(__file__)),
                diagnostic_only=True,
                inputs={
                    p: [src.sha(src.file(k, p).parent / f"{p}_daily.csv") for k in BATCH]
                    for p in src.PERIODS
                },
            )
        )
    )
    for p in src.PERIODS:
        check(p)
