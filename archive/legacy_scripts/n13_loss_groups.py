import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5604"
KS = [5590, 5592, 5593, 5595, 5596, 5597, 5599, 5601, 5603]


def check(p):
    rows = []
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    m = np.load(h)["miss"]
    assert m.min() > 0
    for k in KS:
        f = src.file(k, p)
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        name = src.read(f.parent / "plan.json")["primary"]
        df = pd.read_csv(f.parent / f"{p}_daily.csv", dtype={"day": str})
        np.testing.assert_equal(df.day.to_numpy(), np.load(f)["days"])
        np.testing.assert_equal(df.miss.to_numpy(), m)
        delta = df[name + "_500"].to_numpy() - df.control.to_numpy()
        gain = np.rint(delta * m)
        np.testing.assert_allclose(delta * m, gain, atol=1e-8)
        for j in range(4):
            ix = np.searchsorted([250, 500, 1000], m) == j
            if not ix.any():
                continue
            rows.append(
                [
                    k,
                    j,
                    ix.sum(),
                    m[ix].mean(),
                    gain[ix].mean(),
                    np.median(gain[ix]),
                    (gain[ix] > 0).sum(),
                    delta[ix].mean() * 100,
                    delta[ix].sum() * 100 / len(m),
                ]
            )
    result = pd.DataFrame(
        rows, columns="batch band days miss gain median wins pp contribution".split()
    )
    result.to_csv(OUT / f"{p}.csv", index=False)
    log(
        p,
        result[result.batch == 5603].to_string(index=False),
        result.pivot(index="batch", columns="band", values="contribution"),
    )


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                script=src.sha(Path(__file__)),
                diagnostic_only=True,
                inputs={
                    p: [src.sha(src.file(k, p).parent / f"{p}_daily.csv") for k in KS]
                    for p in src.PERIODS
                },
            )
        )
    )
    for p in src.PERIODS:
        check(p)
