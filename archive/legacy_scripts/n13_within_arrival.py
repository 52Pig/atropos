import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_silent_path import grouping
from n13_outside_swap import within
import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5590"
NAMES = "risk mix vol improve reverse rank priceGap beta".split()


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


def select(g, base, sym, x, h, old):
    ids = np.flatnonzero(g >= 0)
    groups = g[ids]
    v, price, _, _, beta, gap, _ = x[:, ids]
    now = h[ids]
    prev = old[ids]
    diff = np.where((prev > 0) & (now > 0), prev - now, np.nan)
    frame = pd.DataFrame(dict(v=v, d=diff, neg=-diff, p=price, g=-gap, b=beta))
    a, d, neg, p, j, b = frame.groupby(groups).rank(pct=True).fillna(0.5).to_numpy().T
    slot = np.argsort(g[base], kind="stable")
    seq = g[base[slot]]
    starts = np.cumsum(np.r_[0, np.bincount(groups, minlength=270)[:-1]])
    at = starts[seq] + within(seq)
    out = []
    for score in (a + d, a, d, neg, np.where(now > 0, -now, -1e8), a + (p + j) / 2, a + b):
        order = ids[np.lexsort((sym[ids], -v, -score, groups))]
        res = base.copy()
        res[slot] = order[at]
        assert np.array_equal(g[res], g[base])
        out.append(res)
    return out


def freeze(p):
    z, x, h, g, base = inputs(p)
    sym = z["symbols"]
    orders = np.empty((len(g), len(NAMES), 500), dtype=np.int32)
    orders[:, 0] = z["orders"][:, 0]
    for i, row in enumerate(g):
        if i % 300 == 0:
            log(p, i)
        orders[i, 1:] = select(
            row, base[i], sym, x[i], h[i], h[i - 5] if i >= 5 else np.zeros_like(h[i])
        )
    assert not z["blocked"][np.arange(len(g))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    out = OUT / f"{p}.npz"
    np.savez(
        out, orders=orders, **{k: z[k] for k in ["vol", "blocked", "days", "symbols", "groups"]}
    )
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen")


def bound(p):
    g = np.load(src.file(5589, p))["g"]
    f = src.file(4310, p)
    base = np.load(f)["orders"][:, src.read(f.parent / "plan.json")["names"].index("steadyTilt")]
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0
    hits = [
        np.minimum(
            np.bincount(row[b], minlength=270), np.bincount(row[t & (row >= 0)], minlength=270)
        ).sum()
        for row, b, t in zip(g, base, y, strict=True)
    ]
    df = pd.DataFrame(dict(day=np.load(f)["days"], upper=hits / m))
    df.to_csv(OUT / f"{p}_upper.csv", index=False)
    log(p, "upper", df.upper.mean())


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary="mix",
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
        bound(p)
