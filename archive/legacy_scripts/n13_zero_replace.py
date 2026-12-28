import sys
import json
from pathlib import Path
import numpy as np
from n13_minute_phase import log
from n13_silent_path import grouping

import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5614"
NAMES = "risk repair opposite matched".split()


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


def pick(x, sym, w, votes, base):
    eligible = (x[0] > 0) & (votes == 0)
    eligible[base] = False
    pool = np.flatnonzero(eligible)
    pool = pool[np.argsort(sym[pool])]
    tail = base[::-1][:100]
    result = np.tile(base, (3, 1))
    if not len(pool):
        return result
    ids = np.r_[tail, pool]
    a = w[1:, ids, :4].astype(float)
    assert len(a) == 20 and np.isfinite(a).all() and (a > 0).all()
    repair = np.median(np.log(a[:, :, 3] / a[:, :, 2]), 0)
    spread = np.median(np.log(a[:, :, 1] / a[:, :, 2]), 0)
    features = np.vstack((x[:3, ids], np.log(np.maximum(spread, 1e-12))))
    dist = np.zeros((100, len(pool)))
    for col, limit in zip(features, [0.05, 0.15, 0.15, np.log(1.1)], strict=True):
        diff = (col[:100, None] - col[None, 100:]) / limit
        dist += np.where(abs(diff) <= 1, diff**2, np.inf)
    dist[spread[:100] <= 0] = np.inf
    for i, row in enumerate(dist):
        j = row.argmin()
        if np.isfinite(row[j]):
            dist[:, j] = np.inf
            delta = repair[100 + j] - repair[i]
            result[2, 499 - i] = pool[j]
            if abs(delta) >= 0.002:
                result[int(delta < 0), 499 - i] = pool[j]
    return result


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
        orders[i, 1:] = pick(x[i], sym, data[41 + i : 62 + i], votes[i], base[i])
        if i in (0, 250, 650, 900):
            np.testing.assert_equal(
                orders[i, 1:], pick(x[: i + 1][-1], sym, data[: 62 + i][-21:], votes[i], base[i])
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
                primary="repair",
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
        z = np.load(OUT / f"{p}.npz")
        b = inputs(p)[-1]
        hist = src.ROOT / "independent500_10" / p / "history.npz"
        assert src.sha(hist) == src.read(hist.with_suffix(".json"))["digest"]
        y = np.load(hist)["label"] == 1
        m = y.sum(1)
        np.testing.assert_equal(m, np.load(hist)["miss"])
        for name, order in zip(NAMES[1:], z["orders"].transpose(1, 0, 2)[1:], strict=True):
            count = (b != order).sum(1)
            hits = np.take_along_axis(y, b, 1).sum(1)
            log(p, name, count.mean(), (count > 0).sum(), np.mean(np.minimum(m, hits + count) / m))
