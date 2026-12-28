"""Test whether peer threshold crossings persist beyond the observation window."""

import os
import time
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

import n13_peer_partition as source

OUT = source.ROOT / "independent500_5519"
NAMES = ["risk", "now", "lag5", "lag10", "lag15", "mean", "reverse", "acceleration"]


ACTIVE = sys.argv[1:] == ["5520"]
if ACTIVE:
    OUT = source.ROOT / "independent500_5520"
    NAMES = ["risk", "active", "up", "trimmed", "reverse", "close"]


def pct(x):
    assert np.isfinite(x).all()
    return pd.Series(x).rank(pct=True).to_numpy()


def independent(data, t, ids, g):
    c = data[t - 20 : t + 1, ids, 3]
    r = np.diff(np.log(c * data[t - 20 : t + 1, ids, 6]), axis=0)
    count = np.bincount(g)[g] - 1
    sums = np.array([np.bincount(g, weights=row)[g] for row in r])
    fallback = (r.sum(1, keepdims=True) - r) / (len(g) - 1)
    peers = np.where((count >= 10) & (g < 64), (sums - r) / np.maximum(count, 1), fallback)
    e = r - peers

    def upper(x):
        a = np.maximum(x, 0) ** 2
        return pct(a.mean(0)), pct(np.partition(a, 17, axis=0)[:18].mean(0))

    u1, u2 = upper(e)
    v1, v2 = upper(r)
    a = 0.25 * (pct(e.std(0)) - pct(r.std(0)))
    b = 0.25 * (u1 - v1)
    d = 0.25 * (u2 - v2)
    close = pct(np.median(np.log(data[t - 19 : t + 1, ids, 1] / c[1:]), axis=0))
    return [0, a, b, d, -a, d + 0.1 * (0.5 - close)]


def residual(start, end, tier, group):
    valid = (start > 0) & (end > 0) & np.isfinite(start + end)
    hit = valid & (end > 1.03 * start)
    rate = np.bincount(tier, weights=hit) / np.maximum(1, np.bincount(tier, weights=valid))
    x = (hit - rate[tier]) * valid
    a = np.bincount(group, weights=x)[group] - x
    b = np.bincount(group, weights=valid)[group] - valid
    return np.where(group < 64, a / (b + 20), 0)


def generate(data, sym, groups, vol):
    n = len(groups)
    orders = np.empty((n, len(NAMES), 500), np.int32)
    signal = np.zeros_like(vol)
    for i in range(n):
        ids = np.flatnonzero(vol[i] > 0)
        v = vol[i, ids]
        tier = np.ceil(10 * v).astype(int)
        g = groups[i, ids] // 2
        if ACTIVE:
            variants = independent(data, i + 61, ids, g)
            signal[i, ids] = variants[1]
        else:
            terms = []
            for lag in (0, 5, 10, 15):
                t = i + 61 - lag
                start = data[t - 4, ids, 1] * data[t - 4, ids, 6]
                end = data[t, ids, 3] * data[t, ids, 6]
                terms.append(residual(start, end, tier, g))
            signal[i, ids] = terms[0]
            variants = [0, *terms, np.mean(terms, 0), -terms[0], terms[0] - np.mean(terms[1:], 0)]
        for j, delta in enumerate(variants):
            orders[i, j] = ids[np.lexsort((sym[ids], -v - delta))[:500]]
        if i % 300 == 0:
            print(time.ctime(), i, flush=True)
    return orders, signal


def freeze(p):
    parent = source.file(5518, p)
    assert source.sha(parent) == parent.with_suffix(".sha").read_text()
    panel = np.load(source.ROOT / source.PERIODS[p])
    data = panel["data"]
    z = np.load(parent)
    days, sym, groups, vol, blocked = [
        z[k] for k in ("days", "symbols", "groups", "vol", "blocked")
    ]
    assert np.array_equal(days, panel["days"]) and np.array_equal(sym, panel["symbols"])
    if p == "recent":
        bj = np.load(source.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    orders, signal = generate(data, sym, groups, vol)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    assert not blocked[np.arange(len(days))[:, None, None], orders].any()
    n = 252
    data[n + 61 :] = 1e6
    test, x = generate(data, sym, groups[:n], vol[:n])
    np.testing.assert_equal(test, orders[:n])
    np.testing.assert_equal(x, signal[:n])
    f = OUT / f"{p}.npz"
    np.savez(
        f,
        days=days,
        symbols=sym,
        vol=vol,
        groups=groups,
        blocked=blocked,
        orders=orders,
        signal=signal,
    )
    f.with_suffix(".sha").write_text(source.sha(f))


def contrast(p):
    z = np.load(OUT / f"{p}.npz")
    ctrl = source.file(4310, p)
    base = np.load(ctrl)["orders"][
        :, source.read(ctrl.parent / "plan.json")["names"].index("steadyTilt")
    ]
    y = np.load(source.ROOT / "independent500_10" / p / "history.npz")["label"] == 1
    t = np.ceil(10 * z["vol"])
    eligible = (t >= 6) & (t <= 9)
    eligible[np.arange(len(y))[:, None], base] = False
    sym = z["symbols"]
    rows = []
    for i, s in enumerate(z["signal"]):
        ids = np.flatnonzero(eligible[i])
        ranked = ids[np.lexsort((sym[ids], -s[ids]))]
        k = len(ids) // 5
        assert k > 0
        rows.append([k, y[i, ranked[:k]].mean(), y[i, ranked[-k:]].mean()])
    df = pd.DataFrame(rows, columns=["size", "high", "low"], index=z["days"])
    df["diff"] = df.high - df.low
    df.to_csv(OUT / f"{p}_contrast.csv")
    take = (np.random.default_rng(5519).integers(len(y), size=(2000, 61, 1)) + np.arange(20)) % len(
        y
    )
    print(
        p,
        df.mean().to_dict(),
        np.quantile(
            df["diff"].to_numpy()[take.reshape(2000, -1)[:, : len(y)]].mean(1), [0.025, 0.975]
        ),
    )


if __name__ == "__main__":
    print(time.ctime(), os.getpid(), sys.argv, flush=True)
    OUT.mkdir()
    cfg = dict(
        code=source.sha(Path(__file__)),
        parent=source.sha(Path(source.__file__)),
        names=NAMES,
        primary=NAMES[1],
        budgets=[300, 400, 500],
        target=0.3,
        inputs={},
    )
    for p in source.PERIODS:
        hashes = source.audit(p)
        assert hashes == source.read(source.OUT / "plan.json")["inputs"][p]
        cfg["inputs"][p] = hashes + [source.sha(source.file(5518, p))]
    (OUT / "plan.json").write_text(json.dumps(cfg, indent=2))
    for p in source.PERIODS:
        freeze(p)
    for p in source.PERIODS:
        source.evaluate(p, OUT, NAMES)
        contrast(p)
