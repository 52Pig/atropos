"""Overnight and intraday tail dependence."""

import json
import sys
from pathlib import Path

import n13_path_symmetry as diag
import n13_peer_partition as src
import numpy as np
import pandas as pd
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5565"
NAMES = "risk relay reverse intoGap intoDay sum lower asymmetry pure".split()


def waves(data):
    size = data.shape[1]
    old = np.full(size, np.nan)
    prev = np.full(size, np.nan)
    sums = np.zeros((2, 7, size))
    buf = np.zeros((60, 2, 7, size))
    for i, row in enumerate(data):
        o, c, v, a = row[:, [0, 3, 4, 6]].astype(float).T
        ok = (o > 0) & (c > 0) & (a > 0) & (v > 0) & np.isfinite([o, c, v, a]).all(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(ok & np.isfinite(prev), [np.log(o * a / prev), np.log(c / o)], np.nan)
        gap, day = pd.DataFrame(r.T).rank(pct=True).to_numpy().T
        prev = np.where(ok, c * a, np.nan)
        sums -= buf[i % 60]
        for j, (x, y) in enumerate(((old, gap), (gap, day))):
            good = np.isfinite(x + y)
            u = (x > 0.8) & good
            w = (y > 0.8) & good
            b = (x < 0.2) & good
            d = (y < 0.2) & good
            buf[i % 60, j] = [good, u, w, u & w, b, d, b & d]
        sums += buf[i % 60]
        old = day
        if i >= 61:
            n, u, w, z, b, d, h = sums.transpose(1, 0, 2)
            f, g = np.where(n >= 40, (z - u * w / np.maximum(n, 1)) / (n + 20), 0)
            l1, l2 = np.where(n >= 40, (h - b * d / np.maximum(n, 1)) / (n + 20), 0)
            yield np.stack([f - g, f, g, f + g, l1 - l2, f - g - l1 + l2, n.min(0)])


def select(raw, v, sym):
    ids = np.flatnonzero(v > 0)
    base = v[ids]

    def top(s):
        return ids[np.lexsort((sym[ids], -base, -s))[:500]]

    e, u, d, b, n, w = pd.DataFrame(raw[:6, ids].T).rank(pct=True).to_numpy().T - 0.5
    return np.stack([*[top(base + 0.25 * q) for q in [0, e, -e, u, d, b, n, w]], top(e)])


def freeze(p, inputs):
    f = src.file(5518, p)
    assert inputs == [src.sha(f), *src.audit(p)]
    z = np.load(f)
    days, sym, v, blocked, groups = [z[k] for k in ("days", "symbols", "vol", "blocked", "groups")]
    panel = np.load(src.ROOT / src.PERIODS[p])
    np.testing.assert_equal(days, panel["days"])
    np.testing.assert_equal(sym, panel["symbols"])
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    np.testing.assert_equal(blocked, np.load(src.file(5353, p))["ranks"].any(1))
    orders = []
    audit = []
    for i, raw in enumerate(waves(data)):
        if i % 300 == 0:
            log(p, i, days[i])
        orders.append(select(raw, v[i], sym))
        audit.append([days[i], (raw[6, v[i] > 0] >= 40).sum()])
    for i in (100, 400, 900):
        for raw in waves(data[: 62 + i]):
            pass
        np.testing.assert_equal(select(raw, v[i], sym), orders[i])
    orders = np.stack(orders)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert not blocked[np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    df = pd.DataFrame(audit, columns="day usable".split())
    df.to_csv(OUT / f"{p}_audit.csv", index=False)
    target = OUT / f"{p}.npz"
    np.savez(target, orders=orders, vol=v, blocked=blocked, days=days, symbols=sym, groups=groups)
    target.with_suffix(".sha").write_text(src.sha(target))
    log(p, "frozen", df.mean(numeric_only=True).to_dict())


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    inputs = src.read(src.ROOT / "independent500_5536/plan.json")["inputs"]
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                inputs=inputs,
                primary=NAMES[1],
                scripts=[src.sha(Path(x)) for x in [__file__, src.__file__, diag.__file__]],
                k=[300, 400, 500],
                target=0.3,
            )
        )
    )
    for p in src.PERIODS:
        freeze(p, inputs[p])
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
