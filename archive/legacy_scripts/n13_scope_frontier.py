from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5598"
KS = [0, 50, 100, 200, 400, 800, 1600, 99999]


def freeze(p):
    f = src.file(5596, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    np.testing.assert_equal(z["vol"], np.load(src.file(2124, p))["stats"][:, 0])
    np.testing.assert_equal(z["blocked"], np.load(src.file(5353, p))["ranks"].any(1))
    v = z["vol"]
    vote = z["votes"]
    sym = z["symbols"]
    ranks = np.full(v.shape, -1, dtype=np.int32)
    ranks[vote > 0] = 0
    for i, row in enumerate(v):
        ids = np.flatnonzero((row > 0) & (vote[i] == 0))
        ranks[i, ids[np.lexsort((sym[ids], -row[ids]))]] = np.arange(1, len(ids) + 1)
    np.testing.assert_equal(ranks >= 0, v > 0)
    assert not ((ranks >= 0) & z["blocked"]).any()
    target = OUT / f"{p}.npz"
    np.savez(target, ranks=ranks, days=z["days"])
    target.with_suffix(".sha").write_text(src.sha(target))
    log(p, "frozen")


def check(p):
    f = OUT / f"{p}.npz"
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    r = z["ranks"]
    b = src.file(4310, p)
    assert src.sha(b) == src.read(b.with_suffix(".json"))[0]
    ids = np.load(b)["orders"][:, src.read(b.parent / "plan.json")["names"].index("steadyTilt")]
    assert (np.take_along_axis(r, ids, axis=1) == 0).all()
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0
    ref = (np.take_along_axis(y, ids, axis=1).sum(1) / m).mean()
    rows = []
    dfs = []
    for k in KS:
        take = (r >= 0) & (r <= k)
        n = take.sum(1)
        assert n.min() >= 500
        hits = (take & y).sum(1)
        share = hits / m
        upper = np.minimum(500, hits) / m
        random = share * 500 / n
        delta = upper.mean() - random.mean()
        dfs.append(
            pd.DataFrame(
                dict(day=z["days"], extra=k, count=n, share=share, upper=upper, random=random)
            )
        )
        rows.append(
            [
                k,
                n.mean(),
                share.mean(),
                upper.mean(),
                random.mean(),
                (ref - random.mean()) / delta,
                (0.30 - random.mean()) / delta,
            ]
        )
    df = pd.DataFrame(rows, columns="extra size share upper random achieved required".split())
    df.to_csv(OUT / f"{p}_limits.csv", index=False)
    pd.concat(dfs).to_csv(OUT / f"{p}_daily.csv", index=False)
    log(p, df.to_string(index=False))


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                script=src.sha(Path(__file__)),
                diagnostic_only=True,
                inputs={
                    p: src.audit(p) + [src.sha(src.file(5596, p)), src.sha(src.file(4310, p))]
                    for p in src.PERIODS
                },
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        check(p)
