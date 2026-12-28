import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_silent_path import grouping

import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5651"
NAMES = "risk both activity stable reverse outer pure full fullPure".split()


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


def replay(x, sym, base, g, q):
    from n13_outer_migration import score

    orders = np.empty((len(base), len(NAMES) - 1, 500), np.int32)
    for i, b in enumerate(base):
        if i % 300 == 0:
            log("migration", i)
        ids = np.flatnonzero(x[i, 0] > 0)
        parts = np.ceil(x[i, :3][:, ids] * np.array([10, 3, 3])[:, None]).astype(int) - 1
        groups = parts[0] * 9 + parts[1] * 3 + parts[2]
        outer = g[i, ids] >= 0
        np.testing.assert_equal(groups[outer], g[i, ids[outer]])
        assert not np.isin(ids[outer], b).any()
        if i < 600:
            np.testing.assert_equal(score(x, i, ids[outer], groups[outer]), q[i][:, ids[outer]])
        all_scores = score(x, i, ids, groups)
        act, stable = np.nan_to_num(q[i][[16, 7]][:, ids])
        stable = -stable
        main = act + stable
        all_main = np.nan_to_num(all_scores[16]) - np.nan_to_num(all_scores[7])
        v = x[i, 0, ids]
        for j, signal in enumerate([main, act, stable, -main, 0 * main, main, all_main, all_main]):
            eligible = outer if j < 6 else np.ones(len(ids), bool)
            value = signal if j in (5, 7) else v + 0.1 * signal
            k = 100 if j < 5 else 500
            ix = ids[eligible]
            add = ix[np.lexsort((sym[ix], -v[eligible], -value[eligible]))[:k]]
            orders[i, j] = np.r_[b[: 500 - k], add, b[500 - k : 500 - len(add)]]
    return orders


def freeze(p):
    z, x, h, groups, base = inputs(p)
    f = src.file(5650, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    a = np.load(f)
    np.testing.assert_equal(a["days"], z["days"])
    g, q = a["g"], a["q"]
    outside = x[:, 0] > 0
    assert not (outside & z["blocked"]).any()
    rows = np.arange(len(base))[:, None]
    outside[rows, base] = False
    for k, name in [(5646, "joint"), (5647, "near")]:
        f = src.file(k, p)
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        idx = src.read(f.parent / "plan.json")["names"].index(name)
        outside[rows, np.load(f)["orders"][:, idx]] = False
    np.testing.assert_equal(g >= 0, outside)
    sym = z["symbols"]
    orders = np.empty((len(g), len(NAMES), 500), np.int32)
    orders[:, 0] = z["orders"][:, 0]
    orders[:, 1:] = replay(x, sym, base, g, q)
    assert (z["vol"][np.arange(len(g))[:, None, None], orders] > 0).all()
    x[600:, 0] = np.where(x[600:, 0] > 0, 1.00001 - x[600:, 0], 0)
    q[600:] *= -1
    g[600:] = -1
    changed = replay(x[:601], sym, base[:601], g[:601], q[:601])
    np.testing.assert_equal(changed[:600], orders[:600, 1:])
    assert (changed[600] != orders[600, 1:]).any()
    assert not z["blocked"][np.arange(len(g))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    out = OUT / f"{p}.npz"
    np.savez(
        out,
        orders=orders,
        **{k: z[k] for k in ["vol", "blocked", "days", "symbols", "groups"]},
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
                primary="both",
                frozen={
                    p: [src.sha(src.file(k, p)) for k in (5646, 5647, 5650)] for p in src.PERIODS
                },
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

        df = pd.read_csv(OUT / f"{p}_daily.csv")
        assert df.miss.min() > 0
        groups = pd.cut(df.miss, [0, 250, 500, 1000, np.inf])
        tab = df.groupby(groups, observed=True)[["control"] + [n + "_500" for n in NAMES]].mean()
        tab["days"] = groups.value_counts()
        tab.to_csv(OUT / f"{p}_bands_miss.csv")
        log(p, tab[["days", "control", "both_500"]].to_string())
