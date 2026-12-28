"""N13 offline amount-clock experiment."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import n13_peer_partition as src

OUT = src.ROOT / "independent500_5524"
NAMES = ["risk", "floor", "burst", "late", "early", "calendar"]


def replay(data, vol, symbols):
    orders = np.empty((len(vol), len(NAMES), 500), dtype=np.int32)
    for i, v in enumerate(vol):
        if i % 300 == 0:
            print(time.ctime(), i, len(vol), flush=True)
        ids = np.flatnonzero(v > 0)
        x = data[i + 41 : i + 62, ids].astype(float)
        c = x[:, :, 3] * x[:, :, 6]
        a = x[1:, :, 5]
        assert (c > 0).all() and np.isfinite(c).all() and (a > 0).all() and np.isfinite(a).all()
        r2 = np.diff(np.log(c), axis=0) ** 2
        amt = np.cumsum(a, axis=0)
        var = np.cumsum(r2, axis=0)
        edges = [np.zeros(len(ids))]
        cols = np.arange(len(ids))
        for fraction in (0.25, 0.5, 0.75):
            target = amt[-1] * fraction
            j = (amt < target).sum(0)
            edges.append(var[j, cols] - r2[j, cols] * (amt[j, cols] - target) / a[j, cols])
        edges.append(var[-1])
        q = np.sqrt(np.maximum(0, np.diff(edges, axis=0)))
        scale = np.sqrt(var[-1] / 4) + 1e-12
        floor = q.min(0) / scale
        tilt = (q[-1] - q[0]) / (2 * scale)
        calendar = np.sqrt(r2.reshape(4, 5, -1).sum(1).min(0)) / scale
        for j, term in enumerate([0, floor, -floor, tilt, -tilt, calendar]):
            score = v[ids] + 0.1 * term
            orders[i, j] = ids[np.lexsort((symbols[ids], -score))[:500]]
    return orders


def freeze(p, hashes):
    f = src.file(5518, p)
    assert src.sha(f) == hashes[-1] == f.with_suffix(".sha").read_text()
    assert src.audit(p) == hashes[:-1]
    z = np.load(f)
    panel = np.load(src.ROOT / src.PERIODS[p])
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    days, symbols, vol, blocked = [z[k] for k in ("days", "symbols", "vol", "blocked")]
    np.testing.assert_equal(days, panel["days"])
    np.testing.assert_equal(symbols, panel["symbols"])
    np.testing.assert_equal(blocked, np.load(src.file(5353, p))["ranks"].any(1))
    orders = replay(data, vol, symbols)
    assert (np.diff(np.sort(orders, axis=-1), axis=-1) > 0).all()
    assert not blocked[np.arange(len(days))[:, None, None], orders].any()
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    n = 101
    data[61 + n :] = np.nan
    np.testing.assert_equal(orders[:n], replay(data, vol[:n], symbols))
    target = OUT / f"{p}.npz"
    np.savez(
        target,
        orders=orders,
        groups=z["groups"],
        days=days,
        symbols=symbols,
        blocked=blocked,
        vol=vol,
    )
    target.with_suffix(".sha").write_text(src.sha(target))
    print(time.ctime(), p, "frozen", flush=True)


if __name__ == "__main__":
    print(os.getpid(), sys.argv, time.ctime(), flush=True)
    OUT.mkdir()
    inputs = {p: src.audit(p) + [src.sha(src.file(5518, p))] for p in src.PERIODS}
    cfg = dict(
        code=src.sha(Path(__file__)),
        parent=src.sha(Path(src.__file__)),
        inputs=inputs,
        names=NAMES,
        primary="floor",
        target=0.30,
        k=[300, 400, 500],
    )
    (OUT / "plan.json").write_text(json.dumps(cfg, indent=2))
    for p in inputs:
        freeze(p, inputs[p])
    for p in inputs:
        src.evaluate(p, OUT, NAMES)
