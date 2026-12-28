import sys
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log


def check(p):
    src.audit(p)
    f = src.file(4310, p)
    assert src.sha(f) == src.read(f.with_suffix(".json"))[0]
    ids = np.load(f)["orders"][:, src.read(f.parent / "plan.json")["names"].index("steadyTilt")]
    cal = np.load(f)["days"]
    ok = np.load(src.file(2124, p))["stats"][:, 0] > 0
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    ms = y.sum(1)
    hits = np.take_along_axis(y, ids, axis=1).cumsum(1)
    table = pd.read_csv(src.file(5602, p).with_suffix(".csv"))
    assert len(table) == 18
    for r in table.itertuples():
        ix = np.array([r.year == "all" or d.startswith(r.year) for d in cal])
        assert ix.sum() == r.days
        m = ms[ix]
        k = r.k
        act = hits[ix, k - 1]
        low = np.maximum(k - ((~y) & ok).sum(1)[ix], 0)
        up = np.minimum(k, (y & ok).sum(1)[ix])
        scaled = np.minimum(act * r.multiplier, up)
        weights = np.sort(np.repeat(1.0 / m, up - low))[::-1]
        count = np.searchsorted(np.cumsum(weights) + np.sum(low / m), 0.30 * len(m)) + 1 + low.sum()
        np.testing.assert_allclose(
            [
                count / (k * r.days),
                np.mean(act / m),
                act.mean() / k,
                scaled.mean() / k,
                np.mean(scaled / m),
            ],
            [r.floor, r.recall, r.precision, r.scaled, 0.3],
            atol=1e-10,
            rtol=0,
        )
    log(p, len(table), "passed")


if __name__ == "__main__":
    log(sys.argv)
    for p in src.PERIODS:
        check(p)
