"""Historical path variation and pre-registered candidates. No outcome access."""

import sys
import json
from pathlib import Path
import n13_peer_partition as src
from n13_minute_phase import log
import numpy as np
import pandas as pd

OUT = src.ROOT / "independent500_5552"
POOL = src.ROOT / "independent500_5554"
FEATURES = "roundtrip upward downward trend fine coarse small medium persistent".split()
NAMES = ["risk", *FEATURES, "inverse", "pure", "middle"]


def path(x):
    # state 0 is closed, state 1 retains an open interval
    c = np.array([0.01, 0.03, 0.06])[:, None]
    closed = np.zeros((3, x.shape[1]))
    opened = np.broadcast_to(-x[0], closed.shape)
    for point in x[1:]:
        closed, opened = np.maximum(closed, opened + point - c), np.maximum(opened, closed - point)
    return closed


def naive(x):
    res = np.zeros((len(x), 3, x.shape[1]))
    for j in range(1, len(x)):
        best = (res[:j] - x[:j, None, :]).max(0) + x[j] - np.array([0.01, 0.03, 0.06])[:, None]
        res[j] = np.maximum(res[j - 1], best)
    return res[-1]


def features(data, check=False):
    assert data.shape[0] == 21 and (data > 0).all() and np.isfinite(data).all()
    x = (
        np.log(data[:, :, [0, 3]].astype(float) * data[:, :, 6, None])
        .transpose(0, 2, 1)
        .reshape(42, -1)
    )
    up, down = path(x), path(-x)
    r = np.minimum(up, down)
    early, late = x[:22], x[-22:]
    stable = np.minimum.reduce([path(early), path(-early), path(late), path(-late)])
    if check:
        for arr in (x, -x, early, -early, late, -late):
            np.testing.assert_allclose(path(arr[:, :32]), naive(arr[:, :32]), rtol=0, atol=1e-12)
    vals = np.column_stack(
        [r[1], up[1], down[1], up[1] - down[1], r[0], r[2], r[0] - r[1], r[1] - r[2], stable[1]]
    )
    # Ensure numerical ties in equal increments are stable.
    return (
        pd.DataFrame(np.round(vals, 12)).rank(pct=True, method="average").to_numpy(dtype=np.float32)
    )


def select(score, v, sym):
    ids = np.flatnonzero(v > 0)
    base = v[ids]
    tick = sym[ids]

    def top(s):
        return ids[np.lexsort((tick, -base, -s))[:500]]

    main = score[:, 0] - 0.5
    middle = (base > 0.5) & (base <= 0.75)
    return np.stack(
        [
            top(base),
            *[top(base + 0.4 * (q - 0.5)) for q in score.T],
            top(base - 0.4 * main),
            top(main),
            top(base + 0.8 * middle * np.maximum(0, main)),
        ]
    )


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
    scores = np.zeros((*v.shape, len(FEATURES)), np.float32)
    orders = []
    for i, d in enumerate(days):
        if i % 250 == 0:
            log(p, i, d)
        ids = np.flatnonzero(v[i] > 0)
        scores[i, ids] = features(data[i + 41 : i + 62, ids, :7], i in (0, 100, 400, 900))
        orders.append(select(scores[i, ids], v[i], sym))
    orders = np.stack(orders)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert not blocked[np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    for i in (900, 400, 100):
        data[i + 62 :] = np.nan
        ids = np.flatnonzero(v[i] > 0)
        check = features(data[: i + 62][-21:, ids, :7])
        np.testing.assert_equal(check, scores[i, ids])
        np.testing.assert_equal(select(check, v[i], sym), orders[i])
    target = OUT / f"{p}.npz"
    np.savez(target, days=days, scores=scores)
    target.with_suffix(".sha").write_text(src.sha(target))
    target = POOL / f"{p}.npz"
    np.savez(target, orders=orders, vol=v, blocked=blocked, days=days, symbols=sym, groups=groups)
    target.with_suffix(".sha").write_text(src.sha(target))
    log(p, "frozen", len(orders), int((v > 0).sum()))


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    POOL.mkdir()
    inputs = src.read(src.ROOT / "independent500_5536/plan.json")["inputs"]
    cfg = dict(
        names=NAMES,
        features=FEATURES,
        inputs=inputs,
        primary=NAMES[1],
        script=src.sha(Path(__file__)),
        k=[300, 400, 500],
        target=0.3,
        round_digits=12,
    )
    for folder in [OUT, POOL]:
        (folder / "plan.json").write_text(json.dumps(cfg, indent=2))
    for p in src.PERIODS:
        freeze(p, inputs[p])
    (POOL / "activation.json").write_text(
        json.dumps({str(f): src.sha(f) for folder in [OUT, POOL] for f in folder.glob("*.npz")})
    )
