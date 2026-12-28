"""Survival probabilities in strong and weak markets."""

import json
import sys
from pathlib import Path

import n13_path_symmetry as diag
import n13_peer_partition as src
import numpy as np
import pandas as pd
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5567"
NAMES = "risk floor reverse mean weak strong pooled single pure".split()


def waves(data):
    c = data[:, :, 3].astype(float) * data[:, :, 6]
    c[
        (data[:, :, 4] <= 0)
        | (data[:, :, 3] <= 0)
        | (data[:, :, 6] <= 0)
        | ~np.isfinite(data[:, :, [3, 4, 6]]).all(2)
    ] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        r = c[4:] / c[:-4] - 1
    for j in range(1, 4):
        r[~np.isfinite(c[j : j + len(r)])] = np.nan
    center = np.nanmedian(r, axis=1)
    buf = np.zeros((60, 2, 5, c.shape[1]))
    total = np.zeros_like(buf[0])
    for i, x in enumerate(r):
        g = buf[i % 60]
        total -= g
        g.fill(0)
        g[int(center[i] > 0)] = np.vstack(
            [np.isfinite(x), x - center[i] > np.array([0.01, 0.03, 0.05, 0.08])[:, None]]
        )
        total += g
        if i >= 56:
            allrows = total.sum(0)
            common = allrows[1:] / np.maximum(1, allrows[0])
            cond = np.where(total[:, :1] >= 12, total[:, 1:] / np.maximum(1, total[:, :1]), common)
            vals = np.vstack([cond.reshape(8, -1), common])
            vals[:, allrows[0] < 32] = 0
            yield np.vstack([vals, allrows[0]])


def select(raw, v, sym):
    ids = np.flatnonzero(v > 0)
    base = v[ids]

    def top(s):
        return ids[np.lexsort((sym[ids], -base, -s))[:500]]

    r = pd.DataFrame(raw[:12, ids].T).rank(pct=True).to_numpy().T
    agg = np.stack([r[:8].min(0), r[:8].mean(0), r[:4].min(0), r[4:8].min(0), r[8:].min(0), r[9]])
    e, u, d, b, n, w = pd.DataFrame(agg.T).rank(pct=True).to_numpy().T - 0.5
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
    for i, raw in enumerate(waves(data[:-1])):
        if i % 300 == 0:
            log(p, i, days[i])
        orders.append(select(raw, v[i], sym))
        audit.append([days[i], (raw[12, v[i] > 0] >= 32).sum()])
    for i in (100, 400, 900):
        for raw in waves(data[: 61 + i]):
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
