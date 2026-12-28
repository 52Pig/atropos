import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_silent_path import grouping
import n13_peer_partition as src

OUT = src.ROOT / "independent500_5589"


def freeze(p, rng):
    src.audit(p)
    f = src.file(5222, p)
    assert src.sha(f) == src.read(f.with_suffix(".json"))[0]
    h = np.load(f)
    x = np.load(src.file(2124, p))
    np.testing.assert_equal(x["days"], h["days"])
    stats = x["stats"]
    g = grouping(stats, h["ranks"])
    ok = stats[:, 0] > 0
    assert not (ok & np.load(src.file(5353, p))["ranks"].any(1)).any()
    assert g[ok].min() >= 0 and g[ok].max() < 270
    g[~ok] = -1
    shuffled = g.copy()
    side = np.full_like(g, -1, dtype=np.int8)
    for i, row in enumerate(g):
        ids = np.flatnonzero(ok[i])
        assert len(ids) >= 500
        side[i, rng.permutation(ids)] = np.arange(len(ids)) % 2
        for b in range(10):
            sub = ids[row[ids] // 27 == b]
            shuffled[i, sub] = rng.permutation(row[sub])
        np.testing.assert_equal(np.sort(shuffled[i]), np.sort(row))
    target = OUT / f"{p}.npz"
    np.savez(
        target, g=g.astype(np.int16), shuffled=shuffled.astype(np.int16), side=side, days=x["days"]
    )
    target.with_suffix(".sha").write_text(src.sha(target))
    log(p, "frozen")


def expected(n, h, score, limit):
    mass = 0.0
    remaining = limit
    order = np.argsort(-score)
    count = n[order]
    hits = h[order]
    key = score[order]
    split = np.r_[0, np.flatnonzero(np.diff(key) != 0) + 1]
    size = np.add.reduceat(count, split)
    hit = np.add.reduceat(hits, split)
    quota = np.diff(np.minimum(remaining, np.r_[0, np.cumsum(size)]))
    assert quota.sum() == limit
    mass = (quota * hit / np.maximum(1, size)).sum()
    return mass


def describe(group, side, hit):
    ix = side.astype(np.int32) * 270 + group
    n = np.bincount(ix, minlength=540).reshape(2, 270)
    h = np.bincount(ix, weights=hit, minlength=540).reshape(2, 270)
    count = n.sum(0)
    total = h.sum(0)
    upper = expected(count, total, total / np.maximum(count, 1), 500)
    cross = 0.0
    for i in [0, 1]:
        j = 1 - i
        score = np.divide(h[j], n[j], where=n[j] > 0, out=np.full(270, h[j].sum() / n[j].sum()))
        cross += expected(n[i], h[i], score, 250)
    return upper, cross


def check(p):
    f = OUT / f"{p}.npz"
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0
    values = []
    for i, (g, sh, side) in enumerate(zip(z["g"], z["shuffled"], z["side"], strict=True)):
        ok = side >= 0
        row = []
        for a in (g, sh):
            row.extend(describe(a[ok], side[ok], y[i, ok]))
        values.append(np.array(row) / m[i])
    df = pd.DataFrame(
        values, columns="upper cross shuffled_upper shuffled_cross".split(), index=z["days"]
    )
    df.to_csv(OUT / f"{p}.csv")
    log(p, df.mean().to_dict(), df.groupby(df.index.str[:4]).mean())


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                diagnostic_only=True,
                seed=5589,
                script=src.sha(Path(__file__)),
                inputs={p: src.audit(p) + [src.sha(src.file(5222, p))] for p in src.PERIODS},
            )
        )
    )
    rng = np.random.default_rng(5589)
    for p in src.PERIODS:
        freeze(p, rng)
    for p in src.PERIODS:
        check(p)
