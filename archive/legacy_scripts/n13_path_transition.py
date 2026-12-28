import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5574"
NAMES = "risk chain free fixed reverse pure".split()
S = 24


def states(data):
    h, c, v, a, f = data[:, :, [1, 3, 4, 5, 6]].astype(float).transpose(2, 0, 1)
    valid = (h >= c) & (c > 0) & (v > 0) & (a > 0) & (f > 0) & np.isfinite(h + c + v + a + f)
    price = pd.DataFrame(np.where(valid, c * f, np.nan))
    amounts = pd.DataFrame(np.where(valid, a, np.nan))
    ret = np.log(price).diff()
    risk = ret.abs().rolling(20).mean().rank(axis=1, pct=True)
    lo = price.rolling(21).min()
    width = price.rolling(21).max() - lo
    pos = ((price - lo) / width).mask(width == 0, 0.5)
    hot = amounts > amounts.rolling(20).mean().shift()
    g = (np.ceil(risk * 4) - 1) * 6 + np.minimum(2, np.floor(pos * 3)) * 2 + hot
    with np.errstate(invalid="ignore", divide="ignore"):
        return g.fillna(-1).to_numpy(dtype=int), ret.to_numpy(), np.log(c / h)


def step(g, r, c, i):
    mask = (g[i - 1] >= 0) & (g[i] >= 0)
    start = g[i - 1, mask]
    dst = g[i, mask]
    ret = r[i, mask]
    if not len(ret):
        return np.zeros((2, 17, S, S))
    change = np.stack([ret - np.median(ret), c[i, mask]])
    unit = np.rint(100 * change).clip(-8, 8).astype(int) + 8
    ix = ((np.arange(2)[:, None] * 17 + unit) * S + start) * S + dst
    return np.bincount(ix.ravel(), minlength=2 * 17 * S * S).reshape(2, 17, S, S)


def propagate(m, d):
    y = np.zeros((S, d.shape[1] + 16))
    for k, w in enumerate(m):
        y[:, k : k + d.shape[1]] += w @ d
    return y


def predict(count):
    n = count[0].sum((0, 2))
    m = count / np.maximum(n, 1)[None, None, :, None]
    empty = np.flatnonzero(n == 0)
    m[:, 8, empty, empty] = 1
    np.testing.assert_allclose(m.sum((1, 3)), 1, atol=1e-12)
    r, c = m
    static = r.sum(2)[:, :, None] * np.eye(S)
    d = b = np.ones((S, 1))
    for _ in range(4):
        d = propagate(r, d)
        b = propagate(static, b)
    full = propagate(c, d)
    np.testing.assert_allclose(full.sum(1), 1, atol=1e-12)
    return np.stack([full[:, 43:].sum(1), c.sum(0) @ d[:, 35:].sum(1), b[:, 35:].sum(1)])


def select(count, g, v, sym):
    ids = np.flatnonzero(v > 0)
    base = v[ids]
    sub = g[ids]
    score = predict(count)[:, sub]
    score[:, sub < 0] = np.nan
    a, b, c = pd.DataFrame(score.T).rank(pct=True).fillna(0.5).to_numpy().T - 0.5

    def top(x):
        return ids[np.lexsort((sym[ids], -base, -x))[:500]]

    return np.stack(
        [
            top(base),
            top(base + 0.25 * a),
            top(base + 0.25 * b),
            top(base + 0.25 * c),
            top(base - 0.25 * a),
            top(a),
        ]
    )


def freeze(p):
    src.audit(p)
    panel = np.load(src.ROOT / src.PERIODS[p])
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    f = src.file(5568, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    sym = z["symbols"]
    v = z["vol"]
    np.testing.assert_equal(panel["days"], z["days"])
    np.testing.assert_equal(panel["symbols"], sym)
    np.testing.assert_equal(z["blocked"], np.load(src.file(5353, p))["ranks"].any(1))
    g, r, c = states(data)
    buf = np.zeros((126, 2, 17, S, S))
    count = np.zeros_like(buf[0])
    orders = []
    for j in range(21, len(data) - 1):
        count -= buf[j % 126]
        buf[j % 126] = step(g, r, c, j)
        count += buf[j % 126]
        i = j - 60
        if i < 0:
            continue
        if i % 300 == 0:
            log(p, i)
        orders.append(select(count, g[j + 1], v[i], sym))
        if i in (100, 400, 900):
            past = states(data[j - 146 : j + 2])
            short = sum(step(*past, t) for t in range(21, 147))
            np.testing.assert_equal(short, count)
            np.testing.assert_equal(select(short, past[0][-1], v[i], sym), orders[-1])
    orders = np.asarray(orders)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert not z["blocked"][np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    target = OUT / f"{p}.npz"
    np.savez(
        target, orders=orders, **{k: z[k] for k in ["vol", "groups", "symbols", "days", "blocked"]}
    )
    target.with_suffix(".sha").write_text(src.sha(target))
    log(p, "frozen")


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary="chain",
                script=src.sha(Path(__file__)),
                inputs={p: src.audit(p) + [src.sha(src.file(5568, p))] for p in src.PERIODS},
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
