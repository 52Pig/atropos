import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_silent_path import grouping

import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5612"
NAMES = "risk rebound reverse globalrank ratio upper pure zero fine".split()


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


def pick(x, sym, w, votes):
    ids = np.flatnonzero(x[0] > 0)
    a = w[1:, ids, :7].astype(float)
    assert len(a) == 20 and np.isfinite(a).all() and (a > 0).all()
    v, pr, amt = x[:3, ids]
    low = np.log(a[:, :, 3] / a[:, :, 2])
    high = np.log(a[:, :, 1] / a[:, :, 3])
    ratio = np.divide(low, low + high, out=np.full_like(low, 0.5), where=(low + high) > 0)
    feat = pd.DataFrame(np.stack([np.median(z, 0) for z in (low, high, ratio)], 1))

    def rank(bins):
        g = (
            (np.ceil(v * bins) - 1) * 16 + (np.ceil(pr * 4) - 1) * 4 + np.ceil(amt * 4) - 1
        ).astype(int)
        assert g.min() >= 0 and g.max() < bins * 16
        return ((feat.groupby(g).rank().to_numpy() - 0.5) / np.bincount(g)[g, None] - 0.5).T

    q, u, r = rank(10)
    fine = rank(100)[0]
    raw = feat[0].to_numpy()
    glob = feat[0].rank(pct=True).to_numpy() - 0.5
    main = v + 0.2 * q
    return np.stack(
        [
            ids[np.lexsort((sym[ids], -v, -score))[:500]]
            for score in (
                main,
                v - 0.2 * q,
                v + 0.2 * glob,
                v + 0.2 * r,
                v + 0.2 * u,
                raw,
                main + 2 * (votes[ids] == 0),
                v + 0.2 * fine,
            )
        ]
    )


def freeze(p):
    z, x, h, g, base = inputs(p)
    sym = z["symbols"]
    f = src.file(5609, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    np.testing.assert_equal(np.load(f)["days"], z["days"])
    np.testing.assert_equal(np.load(f)["symbols"], sym)
    votes = np.load(f)["counts"]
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
        orders[i, 1:] = pick(x[i], sym, data[41 + i : 62 + i], votes[i])
        if i in (0, 250, 650, 900):
            np.testing.assert_equal(
                orders[i, 1:], pick(x[: i + 1][-1], sym, data[: 62 + i][-21:], votes[i])
            )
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
                primary="rebound",
                script=src.sha(Path(__file__)),
                inputs={
                    p: src.audit(p)
                    + [src.sha(src.file(k, p)) for k in (4310, 5568, 5589, 5222, 5609)]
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
