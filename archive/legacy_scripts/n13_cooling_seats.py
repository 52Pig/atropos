"""Avoid recent strong price events in the independent 500-name pool."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_separate_runs import inputs
import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5657"
NAMES = "risk both either today strong delayed reverse globalCool guarded".split()


def replace(b, other, drop, allow):
    remove = drop[b]
    add = other[allow[other]][: remove.sum()]
    return np.r_[b[~remove], add, b[remove][: remove.sum() - len(add)]]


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
    f = src.file(5655, p)
    plan = src.read(f.parent / "plan.json")
    assert plan["script"] == src.sha(Path(__file__).with_name("n13_cooling_curve.py"))
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    a = np.load(f)
    np.testing.assert_equal(a["days"], z["days"])
    hist = a["seg"]
    ok = x[:, 0] > 0
    np.testing.assert_equal(a["group"] >= 0, ok)
    inside = np.zeros_like(ok)
    inside[np.arange(len(base))[:, None], base] = True
    np.testing.assert_equal((a["group"] % 2 == 1) & ok, inside)
    orders = np.empty((len(base), len(NAMES), 500), np.int32)
    for i, b in enumerate(base):
        if i % 300 == 0:
            log(p, i)
        ids = np.flatnonzero(ok[i])
        rank = ids[np.lexsort((sym[ids], -x[i, 0, ids]))]
        other = rank[~inside[i, rank]]
        earlier = data[i + 51 : i + 62, ids, :7].astype(float)
        assert np.isfinite(earlier).all() and (earlier > 0).all()

        def hot(lag, threshold=1.03):
            last = earlier[-1 - lag]
            start = earlier[-5 - lag]
            val = last[:, 3] * last[:, 6] > threshold * (start[:, 1] * start[:, 6])
            out = np.zeros(len(sym), bool)
            out[ids] = val
            if lag in plan["lags"] and threshold in (1.03, 1.06):
                np.testing.assert_equal(
                    out, hist[plan["lags"].index(lag), i] >= (2 if threshold == 1.03 else 4)
                )
            return out

        today = hot(0)
        prev = hot(1)
        high = hot(0, 1.06)
        highprev = hot(1, 1.06)
        d = hot(5)
        e = hot(6)
        cool = ~(today | prev)
        both = today & prev
        gt = hot(0, 1.03 + 1e-10)
        gp = hot(1, 1.03 + 1e-10)
        orders[i] = np.stack(
            [
                rank[:500],
                replace(b, other, both, cool),
                replace(b, other, today | prev, cool),
                replace(b, other, today, ~today),
                replace(b, other, high & highprev, ~(high | highprev)),
                replace(b, other, d & e, ~(d | e)),
                replace(b, other, cool, both),
                np.r_[rank[~both[rank]], rank[both[rank]]][:500],
                replace(b, other, gt & gp, ~(gt | gp)),
            ]
        )
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert ok[np.arange(len(base))[:, None, None], orders].all()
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
                script=src.sha(Path(__file__)),
                inputs={
                    p: src.audit(p)
                    + [src.sha(src.file(k, p)) for k in (4310, 5568, 5589, 5222, 5655)]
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
