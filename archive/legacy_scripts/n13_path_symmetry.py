"""N13 offline path symmetry experiment."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import n13_peer_partition as src

OUT = src.ROOT / "independent500_5527"
NAMES = ["risk", "floor", "avg", "forward", "arrow", "reverse", "combo"]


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
        # axis 1 of the median is the cross-section
        run = np.vstack([np.zeros(len(ids)), np.cumsum(r, axis=0)])
        ret = run[4:] - run[:-4]
        hi = np.maximum(np.log(high / c), 0)
        lo = np.maximum(np.log(c / low), 0)

        def quality(space):
            return np.clip((space - np.log(1.03)) / 0.04 + 0.5, 0, 1).mean(0)

        paths = np.array(
            [
                quality(ret - hi[:-4]),
                quality(-ret - lo[:-4]),
                quality(-ret - hi[4:]),
                quality(ret - lo[4:]),
            ]
        )
        avg = paths.mean(0)
        diff = paths[0] - paths[2]
        for j, score in enumerate(
            [v[ids], paths.min(0), avg, paths[0], diff, -diff, avg + 0.5 * diff]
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


def changes(p, out, names):
    import pandas as pd

    ref = src.file(4310, p)
    z = np.load(out / f"{p}.npz")
    y = np.load(src.ROOT / "independent500_10" / p / "history.npz")["label"] == 1
    m = y.sum(1)
    base = np.load(ref)["orders"][
        :, src.read(ref.parent / "plan.json")["names"].index("steadyTilt")
    ]
    rows = np.arange(len(m))[:, None]
    inside = np.zeros_like(y)
    inside[rows, base] = True
    rec = []
    orders = z["orders"]
    for j, name in enumerate(names):
        selected = np.zeros_like(y)
        selected[rows, orders[:, j]] = True
        incoming = selected & ~inside
        outgoing = inside & ~selected
        count = incoming.sum(1)
        gain = (incoming & y).sum(1)
        loss = (outgoing & y).sum(1)
        np.testing.assert_equal(count, outgoing.sum(1))
        rec.append(
            [
                name,
                count.mean(),
                gain.mean(),
                loss.mean(),
                gain.sum() / count.sum() if count.any() else np.nan,
                loss.sum() / count.sum() if count.any() else np.nan,
                np.nanmean((gain - loss) / np.where(m > 0, m, np.nan)),
            ]
        )
    pd.DataFrame(rec, columns="name swaps gain loss in_rate out_rate delta".split()).to_csv(
        out / f"{p}_changes.csv", index=False
    )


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
        changes(p, OUT, NAMES)
