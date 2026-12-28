import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_silent_path import grouping

import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5592"
NAMES = "risk migrate m25 m100 vol change reverse level".split()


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


def pick(g, base, x, sym):
    out = np.tile(base, (len(NAMES) - 1, 1))
    if len(x) < 11:
        return out
    active = np.bincount(g[base], minlength=270) > 0
    ids = np.flatnonzero((g >= 0) & ~active[g] & (x[:, 0] > 0).all(0))
    if not len(ids):
        return out
    v = x[-1, 0, ids]
    diff = x[-4:].mean(0) - x[:4].mean(0)
    a, b, c, d, e, f = (
        pd.DataFrame(
            np.stack(
                [v, diff[0, ids], diff[2, ids], -x[-1, 6, ids], -diff[0, ids], -diff[2, ids]], 1
            )
        )
        .rank(pct=True)
        .to_numpy()
        .T
    )
    primary = a + b + c + d
    for row, score, k in zip(
        out,
        [primary, primary, primary, a, b + c, e + f, a + d],
        [50, 25, 100, 50, 50, 50, 50],
        strict=True,
    ):
        size = min(k, len(ids))
        order = ids[np.lexsort((sym[ids], -v, -score))[:size]]
        row[-size:] = order
        assert not active[g[order]].any()
    return out


def freeze(p):
    z, x, h, g, base = inputs(p)
    sym = z["symbols"]
    orders = np.empty((len(g), len(NAMES), 500), dtype=np.int32)
    orders[:, 0] = z["orders"][:, 0]
    for i, row in enumerate(g):
        if i % 300 == 0:
            log(p, i)
        orders[i, 1:] = pick(row, base[i], x[max(0, i - 10) : i + 1], sym)
    assert not z["blocked"][np.arange(len(g))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    out = OUT / f"{p}.npz"
    np.savez(
        out, orders=orders, **{k: z[k] for k in ["vol", "blocked", "days", "symbols", "groups"]}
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
                primary="migrate",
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
