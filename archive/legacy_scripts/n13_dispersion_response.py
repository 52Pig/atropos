"""N13 offline dispersion response experiment."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import n13_peer_partition as src
import pandas as pd
import n13_path_symmetry as diagnostics

OUT = src.ROOT / "independent500_5528"
NAMES = ["risk", "cost", "shock", "calm", "floor", "jump", "net", "blend"]


def replay(data, vol, symbols):
    orders = np.empty((len(vol), len(NAMES), 500), dtype=np.int32)
    for i, v in enumerate(vol):
        if i % 300 == 0:
            print(time.ctime(), i, len(vol), flush=True)
        ids = np.flatnonzero(v > 0)
        x = data[i + 41 : i + 62, ids].astype(float)
        c = x[:, :, 3] * x[:, :, 6]
        a = x[:, :, 5]
        assert (c > 0).all() and np.isfinite(c).all() and (a > 0).all() and np.isfinite(a).all()
        high = x[:, :, 1] * x[:, :, 6]
        low = x[:, :, 2] * x[:, :, 6]
        assert (high > 0).all() and (low > 0).all()
        r = np.diff(np.log(c), axis=0)
        r -= np.median(r, axis=1, keepdims=True)
        dispersion = np.median(np.abs(r[:-1]), axis=1)
        idx = np.argsort(dispersion, kind="stable")
        shock, calm = idx[-6:], idx[:6]
        o = x[:, :, 0] * x[:, :, 6]
        assert (o > 0).all()
        hi = np.log(high / c)
        rs = np.sqrt(np.maximum(hi * np.log(high / o) + np.log(low / c) * np.log(low / o), 0))[1:]
        a = np.median(rs[shock + 1], axis=0)
        b = np.median(rs[calm + 1], axis=0)
        floor = np.minimum(a, b)
        d = np.median(rs[shock], axis=0)
        e = np.median(hi[1:][shock + 1], axis=0)
        rank = pd.Series(floor).rank(pct=True).values
        for j, score in enumerate(
            [v[ids], floor - e / 2, a, b, floor, a - d, a - e, (rank + v[ids]) / 2]
        ):
            assert np.isfinite(score).all()
            orders[i, j] = ids[np.lexsort((symbols[ids], -v[ids], -score))[:500]]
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
        diagnostics=src.sha(Path(diagnostics.__file__)),
        parent=src.sha(Path(src.__file__)),
        inputs=inputs,
        names=NAMES,
        primary="cost",
        target=0.30,
        k=[300, 400, 500],
    )
    (OUT / "plan.json").write_text(json.dumps(cfg, indent=2))
    for p in inputs:
        freeze(p, inputs[p])
    for p in inputs:
        src.evaluate(p, OUT, NAMES)
        diagnostics.changes(p, OUT, NAMES)
