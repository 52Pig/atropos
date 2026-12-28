import sys
from itertools import combinations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_silent_path import grouping

import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5636"
NAMES = "risk rare crowd maximum minimum frequency pure returns".split()


def inputs(p):
    files = {k: src.file(k, p) for k in (4310, 5568, 5589, 5222, 5353, 2124)}
    for k in (4310, 5222, 5568, 5589):
        f = files[k]
        assert src.sha(f) == (
            src.read(f.with_suffix(".json"))[0]
            if k in (4310, 5222)
            else f.with_suffix(".sha").read_text()
        )
    a = {k: np.load(f) for k, f in files.items()}
    z = a[5568]
    for t in a.values():
        np.testing.assert_equal(t["days"], z["days"])
        if "symbols" in t:
            np.testing.assert_equal(t["symbols"], z["symbols"])
    x = a[2124]["stats"]
    h = a[5222]["ranks"].astype(np.int32)
    r = a[5353]["ranks"]
    np.testing.assert_equal(np.where((h > 0) & (h <= 100), h, 0), r[:, 6])
    np.testing.assert_equal(z["blocked"], r.any(1))
    np.testing.assert_equal(z["vol"], x[:, 0])
    g = a[5589]["g"]
    np.testing.assert_equal(g, np.where(x[:, 0] > 0, grouping(x, h), -1))
    base = a[4310]["orders"][
        :, src.read(files[4310].parent / "plan.json")["names"].index("steadyTilt")
    ]
    assert (np.take_along_axis(g, base, axis=1) >= 0).all()
    return z, x, h, g, base


def pick(x, sym):
    ids = np.flatnonzero(x[0] > 0)
    v = x[0, ids]
    a = x[1:, ids].astype(float)
    assert (a > 0).all() and (a <= 1).all()
    t = (np.ceil(a * 8) - 1).astype(int)
    n = np.stack([np.bincount(r)[r] - 1 for r in t]).astype(float)
    values = []
    raw = []
    trend = []
    for i, j, k in combinations(range(6), 3):
        key = 64 * t[i] + 8 * t[j] + t[k]
        count = np.bincount(key)[key] - 1
        expected = n[i] * n[j] * n[k] / (len(v) - 1) ** 2
        raw.append(-np.log1p(count))
        values.append(np.log1p(expected) + raw[-1])
        if 2 in (i, j, k):
            trend.append(values[-1])
    q = np.stack(values)
    main = q.mean(0)
    scores = (
        pd.DataFrame(
            np.stack([main, -main, q.max(0), q.min(0), np.mean(raw, 0), main, np.mean(trend, 0)], 1)
        )
        .rank(pct=True)
        .to_numpy()
        .T
    )
    scores = v + 0.5 * scores
    scores[5] = main
    result = np.full(len(sym), np.nan, np.float32)
    result[ids] = main
    return np.stack([ids[np.lexsort((sym[ids], -v, -score))[:500]] for score in scores]), result


def freeze(p):
    z, x, h, g, base = inputs(p)
    sym = z["symbols"]
    rarity = np.full(x[:, 0].shape, np.nan, np.float32)
    orders = np.empty((len(g), len(NAMES), 500), dtype=np.int32)
    orders[:, 0] = z["orders"][:, 0]
    for i in range(len(g)):
        if i % 200 == 0:
            log(p, i)
        orders[i, 1:], rarity[i] = pick(x[i], sym)
        if i in (0, 250, 650, 900):
            np.testing.assert_equal(orders[i, 1:], pick(x[: i + 1][-1], sym)[0])
    assert not z["blocked"][np.arange(len(g))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    out = OUT / f"{p}.npz"
    np.savez(
        out,
        orders=orders,
        rarity=rarity,
        **{k: z[k] for k in ["vol", "blocked", "days", "symbols", "groups"]},
    )
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen")


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary="rare",
                script=src.sha(Path(__file__)),
                inputs={
                    p: src.audit(p) + [src.sha(src.file(k, p)) for k in (4310, 5568, 5589, 5222)]
                    for p in src.PERIODS
                },
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
