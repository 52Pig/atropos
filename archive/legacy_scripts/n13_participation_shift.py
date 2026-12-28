import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_silent_path import grouping

import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5605"
NAMES = "risk joint reverse price amount stable lag pure".split()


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


def pick(x, sym, w):
    ids = np.flatnonzero(x[0] > 0)
    a = w[:, ids, :7].astype(float)
    assert len(a) == 21 and np.isfinite(a).all() and (a > 0).all()
    v = x[0, ids]
    ret = np.diff(np.log(a[:, :, 3] * a[:, :, 6]), axis=0)

    def rank(a):
        return pd.DataFrame(a).rank(axis=1, pct=True).to_numpy() - 0.5

    amt = np.diff(np.log(a[:, :, 5]), axis=0)[1:]
    market = np.diff((ret > 0).mean(1)) + (amt > 0).mean(1) - 0.5
    price = rank(ret[1:] - np.median(ret[1:], axis=1, keepdims=True))
    vol = rank(amt)
    both = (price + vol) / 2

    def align(m, b):
        denom = np.sqrt((m * m).sum() * (b * b).sum(0))
        return np.divide((m[:, None] * b).sum(0), denom, out=np.zeros(len(v)), where=denom > 1e-10)

    sign = np.sign(market[-1])
    stable = align(market, both)
    joint = stable * sign
    q, r, p, t, u, j = rank(
        np.stack(
            [
                joint,
                -joint,
                align(market, price) * sign,
                align(market, vol) * sign,
                stable,
                align(market[:-1], both[1:]) * sign,
            ]
        )
    )
    return np.stack(
        [
            ids[np.lexsort((sym[ids], -v, -score))[:500]]
            for score in (
                v + 0.2 * q,
                v + 0.2 * r,
                v + 0.2 * p,
                v + 0.2 * t,
                v + 0.2 * u,
                v + 0.2 * j,
                q,
            )
        ]
    )


def freeze(p):
    z, x, h, g, base = inputs(p)
    sym = z["symbols"]
    panel = np.load(src.ROOT / src.PERIODS[p])
    np.testing.assert_equal(panel["days"], z["days"])
    np.testing.assert_equal(panel["symbols"], sym)
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    orders = np.empty((len(g), len(NAMES), 500), dtype=np.int32)
    orders[:, 0] = z["orders"][:, 0]
    for i in range(len(g)):
        if i % 200 == 0:
            log(p, i)
        orders[i, 1:] = pick(x[i], sym, data[41 + i : 62 + i])
        if i in (0, 250, 650, 900):
            np.testing.assert_equal(orders[i, 1:], pick(x[: i + 1][-1], sym, data[: 62 + i][-21:]))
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
                primary="joint",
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
