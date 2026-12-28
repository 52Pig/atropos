"""5707 Market breadth and asymmetric dispersion. Offline only."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5707"
NAMES = "risk tail repair reverse upper lower both".split()


def select(c, ids, tail, v, sym):
    r = c[1:, ids] / c[:-1, ids] - 1
    assert r.shape[0] == 20 and np.isfinite(r).all()
    e = r - np.median(r, axis=1)[:, None]
    breadth = (r[-1] > 0).mean()
    u = np.mean(np.maximum(e, 0) ** 2, axis=0) ** 0.5
    d = np.mean(np.minimum(e, 0) ** 2, axis=0) ** 0.5
    signals = [d, u] if breadth >= 0.5 else [u, d]
    signals.extend((u, d, np.minimum(u, d)))
    pos = np.zeros(len(v), int)
    pos[ids[np.lexsort((sym[ids], -v[ids]))]] = np.arange(len(ids))
    assert (v[tail] > 0).all()
    pos[tail] = np.arange(-500, 0)
    ix = np.argsort(pos[ids])
    rank = np.empty(len(ids), int)
    rank[ix] = np.arange(len(ids))
    np.testing.assert_equal(ids[ix[:500]], tail)
    tilt = pd.DataFrame(np.stack(signals, 1)).rank(pct=True).values - 0.5
    return breadth, np.stack([ids[np.lexsort((rank, rank - 400 * x))[:500]] for x in tilt.T])


def freeze(p):
    log(p, "start")
    f = src.file(5518, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    days, sym, vol, blocked, groups = [
        z[k] for k in ("days", "symbols", "vol", "blocked", "groups")
    ]
    b = np.load(src.file(5353, p))
    np.testing.assert_equal(days, b["days"])
    np.testing.assert_equal(blocked, b["ranks"].any(1))
    panel = np.load(src.ROOT / src.PERIODS[p])
    np.testing.assert_equal(panel["days"], days)
    np.testing.assert_equal(panel["symbols"], sym)
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        np.testing.assert_equal(days, bj["days"])
        assert len(np.unique(bj["allcol"])) == len(bj["allcol"])
        data[61:, bj["allcol"], :7] = bj["combined"]
    orders = np.empty((len(days), len(NAMES), 500), dtype=np.int32)
    orders[:, 0] = z["orders"][:, 0]
    ref = src.file(5258, p)
    assert src.sha(ref) == src.read(ref.with_suffix(".json"))[0]
    np.testing.assert_equal(days, np.load(ref)["days"])
    orders[:, 1] = np.load(ref)["orders"][
        :, src.read(ref.parent / "plan.json")["names"].index("tail")
    ]
    breadth = np.empty(len(days))
    c = data[:, :, 3].astype(float) * data[:, :, 6]
    for i, v in enumerate(vol):
        if i % 300 == 0:
            log(p, i)
        t = 61 + i
        ids = np.flatnonzero(v > 0)
        breadth[i], orders[i, 2:] = select(c[t - 20 : t + 1], ids, orders[i, 1], v, sym)
        if i in (1, 600, 1100):
            x = c[t - 20 : t + 10].copy()
            x[21:] = 0
            np.testing.assert_equal(select(x[:21], ids, orders[i, 1], v, sym)[1], orders[i, 2:])
    pd.Series(breadth, index=days, name="breadth").to_csv(OUT / f"{p}_breadth.csv")
    assert not blocked[np.arange(len(days))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    out = OUT / f"{p}.npz"
    np.savez(out, orders=orders, vol=vol, blocked=blocked, days=days, symbols=sym, groups=groups)
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen")


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir(exist_ok=False)
    plan = {
        "names": NAMES,
        "primary": "repair",
        "k": [300, 400, 500],
        "target": 0.30,
        "scripts": [
            src.sha(Path(__file__)),
            src.sha(Path(src.__file__)),
            src.sha(Path(diag.__file__)),
        ],
        "audit": {p: src.audit(p) for p in src.PERIODS},
        "inputs": {
            p: [
                src.sha(src.file(5518, p)),
                src.sha(src.file(5353, p)),
                src.sha(src.file(4310, p)),
                src.sha(src.file(5258, p)),
            ]
            for p in src.PERIODS
        },
    }
    (OUT / "plan.json").write_text(json.dumps(plan))
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)

        daily = pd.read_csv(OUT / f"{p}_daily.csv")
        b = pd.read_csv(OUT / f"{p}_breadth.csv")
        np.testing.assert_equal(b.iloc[:, 0].to_numpy(), daily.day.to_numpy())
        cols = ["miss", "control"] + [n + "_500" for n in NAMES[1:]]
        g = daily[cols].groupby(pd.cut(b.breadth, [-1, 0.3, 0.7, 2], right=False), observed=True)
        report = g.mean()
        report["days"] = g.size()
        report.to_csv(OUT / f"{p}_states.csv")
        log(report.to_string())
