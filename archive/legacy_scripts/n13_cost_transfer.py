import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_silent_path import grouping

import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5597"
NAMES = "risk transfer vol floor distance reverse squeeze globalpool".split()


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


def quant(a):
    px = np.log(a[:, :, [1, 2, 3]].mean(2) * a[:, :, 6])
    order = np.argsort(px, axis=0, kind="stable")
    weights = np.take_along_axis(a[:, :, 5], order, 0).cumsum(0)
    vals = np.take_along_axis(px, order, 0)
    return np.stack(
        [
            vals[(weights < q * weights[-1]).sum(0), np.arange(vals.shape[1])]
            for q in (0.1, 0.3, 0.5, 0.7, 0.9)
        ]
    )


def pick(x, sym, w, base, votes):
    ids = np.flatnonzero(x[0] > 0)
    a = w[:, ids, :7].astype(float)
    assert len(a) == 20 and np.isfinite(a).all() and (a > 0).all()
    diff = quant(a[10:]) - quant(a[:10])
    lo = diff.min(0)
    distance = np.abs(diff).mean(0)
    feat = np.stack((x[0, ids], lo, distance, -lo, diff[0] - diff[-1]), 1)
    fresh = votes[ids] == 0
    assert fresh.sum() >= 50
    new = ids[fresh]
    v, u, d, r, c = pd.DataFrame(feat[fresh]).rank(pct=True).to_numpy().T
    out = np.tile(base, (7, 1))
    for row, score in zip(out[:6], (2 * v + u + d, v, u, d, r, c), strict=True):
        row[-50:] = new[np.lexsort((sym[new], -x[0, new], -score))[:50]]
    v, u, d, _, _ = pd.DataFrame(feat).rank(pct=True).to_numpy().T
    out[-1] = ids[np.lexsort((sym[ids], -x[0, ids], -(2 * v + u + d)))[:500]]
    return out


def freeze(p):
    z, x, h, g, base = inputs(p)
    sym = z["symbols"]
    f = src.file(5596, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    np.testing.assert_equal(np.load(f)["days"], z["days"])
    np.testing.assert_equal(np.load(f)["symbols"], sym)
    votes = np.load(f)["votes"]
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
        orders[i, 1:] = pick(x[i], sym, data[42 + i : 62 + i], base[i], votes[i])
        if i in (0, 250, 650, 900):
            np.testing.assert_equal(
                orders[i, 1:], pick(x[: i + 1][-1], sym, data[: 62 + i][-20:], base[i], votes[i])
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
                primary="transfer",
                script=src.sha(Path(__file__)),
                inputs={
                    p: src.audit(p)
                    + [src.sha(src.file(k, p)) for k in (4310, 5568, 5589, 5222, 5596)]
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
