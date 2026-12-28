import sys
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5621"


def measure(p):
    f = src.file(5620, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    a = np.load(f)["lists"]
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    assert m.min() > 0
    rows = []
    for i, lists in enumerate(a):
        if i % 400 == 0:
            log(p, i)
        ids, inv = np.unique(lists.ravel(), return_inverse=True)
        r = np.full((6, len(ids)), 501, int)
        r[np.arange(6)[:, None], inv.reshape(6, 500)] = np.arange(1, 501)
        tag = (2 ** np.arange(6)) @ (r <= 500)
        best = r.min(0) - 1
        hit = y[i, ids]
        for step in [500, 100, 50, 20, 10]:
            group = tag + 64 * (best // step)
            n = np.bincount(group)
            q = np.bincount(group, weights=hit)[n > 0] / n[n > 0]
            order = np.argsort(-q)
            counts = n[n > 0][order]
            for k in [300, 400, 500]:
                take = np.clip(k - counts.cumsum() + counts, 0, counts)
                assert take.sum() == k
                rows.append((i, step, k, min(k, hit.sum()) / m[i], take @ q[order] / m[i], len(q)))
    df = (
        pd.DataFrame(rows, columns="day step k oracle grouped groups".split())
        .groupby(["step", "k"])
        .mean()
        .drop(columns="day")
    )
    df.to_csv(OUT / f"{p}.csv")
    log(p, df.to_string())


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    for p in src.PERIODS:
        measure(p)
