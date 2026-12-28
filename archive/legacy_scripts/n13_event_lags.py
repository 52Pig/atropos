import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_silent_path import grouping

import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5671"
NAMES = "risk fresh inverse start repeat exit quiet weekly".split()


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


LAGS = [6, 7, 8, 9, 10, 11, 15, 20, 30, 40, 60, 90, 120]


def state(data, n):
    # E(j) first available for this experiment at j+6.
    events = np.full((n, data.shape[1]), -1, np.int8)
    for t in range(6, n):
        a = data[61 + t - 5 : 61 + t, :, :7]
        assert len(a) == 5
        valid = (np.isfinite(a) & (a > 0)).all((0, 2))
        q = a[:, valid].astype(float)
        events[t, valid] = q[-1, :, 3] * q[-1, :, 6] > 1.03 * (q[0, :, 1] * q[0, :, 6])
    st = np.full_like(events, -1)
    st[1:] = np.where((events[1:] >= 0) & (events[:-1] >= 0), 2 * events[:-1] + events[1:], -1)
    return st


def select(i, v, sym, states):
    ids = np.flatnonzero(v > 0)
    cur = states[i, ids]
    flags = states[max(0, i - 5) : i + 1, ids]

    def feature(q):
        return (q == 1).astype(float) - (q == 3)

    q = feature(cur)
    sigs = [q, -q, cur == 1, cur == 3, cur == 2, cur == 0, feature(flags).sum(0) / 6]
    risk = v[ids].astype(float)
    return np.stack([ids[np.lexsort((sym[ids], -risk, -(risk + 0.15 * f)))[:500]] for f in sigs])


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
    orders = np.empty((len(g), len(NAMES), 500), dtype=np.int32)
    orders[:, 0] = z["orders"][:, 0]

    st = state(data, len(g))
    v = z["vol"]
    for i in range(len(g)):
        if i % 300 == 0:
            log(p, i)
        orders[i, 1:] = select(i, v[i], sym, st)
    for i in [900, 600, 250]:
        data[61 + i :, :, :7] = 1
        altered = state(data, i + 2)
        np.testing.assert_array_equal(st[: i + 1], altered[: i + 1])
        assert (st[i + 1] != altered[i + 1]).any()
        np.testing.assert_array_equal(orders[i, 1:], select(i, v[i], sym, altered))
    groups = np.where(
        v > 0,
        ((np.ceil(v * 10) - 1) * 3 + np.ceil(x[:, 1] * 3) - 1) * 3 + np.ceil(x[:, 2] * 3) - 1,
        -1,
    ).astype(np.int16)
    assert ((groups[v > 0] >= 0) & (groups[v > 0] < 90)).all()
    assert not z["blocked"][np.arange(len(g))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    out = OUT / f"{p}.npz"
    np.savez(
        out,
        orders=orders,
        states=st,
        strata=groups,
        **{k: z[k] for k in ["vol", "blocked", "days", "symbols", "groups"]},
    )
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen")


def compare(p):
    f = OUT / f"{p}.npz"
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    np.testing.assert_array_equal(y.sum(1), np.load(h)["miss"])
    st, g, days = z["states"], z["strata"], z["days"]
    rows = []
    for i in range(121, len(days)):
        ids = np.flatnonzero(g[i] >= 0)
        for lag in LAGS:
            q = st[i + 6 - lag, ids]
            ok = (q == 1) | (q == 3)
            codes = g[i, ids[ok]] * 2 + (q[ok] == 3)
            a, b = np.bincount(codes, minlength=180).reshape(-1, 2).T
            u, v = np.bincount(codes, weights=y[i, ids[ok]], minlength=180).reshape(-1, 2).T
            w = np.minimum(a, b)
            keep = w >= 2
            n = w[keep].sum()

            def rate(hits, count):
                return np.dot(w[keep], hits[keep] / count[keep]) / n if n else np.nan

            rows.append([days[i], lag, n, a.sum(), b.sum(), rate(u, a), rate(v, b)])
    df = pd.DataFrame(rows, columns="day lag pairs starts repeats fresh repeat".split())
    df["delta"] = df.fresh - df.repeat
    df.to_csv(OUT / f"{p}_pair_daily.csv", index=False)
    table = df.groupby("lag").mean(numeric_only=True)
    mat = df.pivot(index="day", columns="lag", values="delta").to_numpy()
    n = len(mat)
    table["valid"] = np.isfinite(mat).sum(0)
    rng = np.random.default_rng(5671)
    w = np.empty((4000, n))
    for j in range(len(w)):
        ids = (rng.integers(n, size=((n + 19) // 20, 1)) + np.arange(20)) % n
        w[j] = np.bincount(ids.ravel()[:n], minlength=n)
    boot = (w @ np.nan_to_num(mat)) / (w @ np.isfinite(mat).astype(float))
    err = boot - table.delta.to_numpy()
    se = err.std(0, ddof=1)
    assert np.all(se > 0)
    band = np.quantile(np.max(abs(err / se), axis=1), 0.975) * se
    table["low"] = table.delta - band
    table["high"] = table.delta + band
    table.to_csv(OUT / f"{p}_pair_summary.csv")
    log(p, table.to_string())


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary="fresh",
                lags=LAGS,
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

        compare(p)
