"""N13 5700. Return-shape and market-residual signals, frozen before labels."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5700"
NAMES = "risk skew persistence residual beta_shape wick_shape combined".split()


def inputs(p):
    f = src.file(5518, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    days, sym, vol, blocked = [z[k] for k in ("days", "symbols", "vol", "blocked")]
    np.testing.assert_equal(blocked, np.load(src.file(5353, p))["ranks"].any(1))
    ref = src.file(4310, p)
    assert src.sha(ref) == src.read(ref.with_suffix(".json"))[0]
    base = np.load(ref)["orders"][
        :, src.read(ref.parent / "plan.json")["names"].index("steadyTilt")
    ]
    g = np.load(src.file(5518, p))["groups"]
    np.testing.assert_equal(days, np.load(src.file(5518, p))["days"])
    return z, days, sym, vol, blocked, base, g


def pct(values):
    return pd.DataFrame(values).rank(pct=True, method="average").to_numpy() - 0.5


def pick(v, sym, w):
    ids = np.flatnonzero(v > 0)
    a = w[:, ids, :7].astype(float)
    assert a.shape[0] == 60
    valid = np.isfinite(a).all((0, 2)) & (a > 0).all((0, 2))
    if valid.sum() < 500:
        fallback = ids[np.lexsort((sym[ids], -v[ids]))[:500]]
        return np.stack([fallback] * len(NAMES[1:]))
    a = a[:, valid]
    c = a[:, :, 3] * a[:, :, 6]
    o = a[:, :, 0] * a[:, :, 6]
    h = a[:, :, 1] * a[:, :, 6]
    l = a[:, :, 2] * a[:, :, 6]
    ret = np.diff(np.log(c), axis=0)
    market = np.nanmedian(ret, axis=1)
    excess = ret - market[:, None]
    last20 = ret[-20:]
    positive = np.maximum(last20, 0).sum(0)
    negative = np.maximum(-last20, 0).sum(0)
    skew = (positive - negative) / np.maximum(positive + negative, 1e-8)
    persistence = (last20 > 0).mean(0) - 0.5
    beta = np.sum((ret - ret.mean(0)) * (market[:, None] - market.mean()), axis=0)
    beta /= np.maximum(np.sum((market - market.mean()) ** 2), 1e-8)
    residual = np.mean(excess[-5:], axis=0) / np.maximum(np.std(excess, axis=0), 1e-8)
    wick = (c[-1] - l[-1]) / np.maximum(h[-1] - l[-1], 1e-8)
    prior_wick = np.median(
        (c[-21:-1] - l[-21:-1]) / np.maximum(h[-21:-1] - l[-21:-1], 1e-8), axis=0
    )
    wick_shape = wick - prior_wick
    shape = 0.5 * skew + 0.5 * persistence
    raw = np.column_stack(
        [skew, persistence, residual, -np.abs(beta - 0.8) + residual, wick_shape, shape + residual]
    )
    raw[~np.isfinite(c[-1])] = np.nan
    ranked = pct(raw)
    ranked[~np.isfinite(ranked)] = -1
    scores = np.full((len(ids), ranked.shape[1]), -np.inf)
    scores[valid] = ranked
    orders = [
        ids[np.lexsort((sym[ids], -v[ids], -(v[ids] + 0.25 * scores[:, j])))[:500]]
        for j in range(ranked.shape[1])
    ]
    return np.stack(orders)


def freeze(p):
    z, days, sym, vol, blocked, base, groups = inputs(p)
    panel = np.load(src.ROOT / src.PERIODS[p])
    np.testing.assert_equal(panel["days"], days)
    np.testing.assert_equal(panel["symbols"], sym)
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    orders = np.empty((len(days), len(NAMES), 500), dtype=np.int32)
    orders[:, 0] = base
    for i, day in enumerate(days):
        if i % 200 == 0:
            log(p, i, day)
        orders[i, 1:] = pick(vol[i], sym, data[2 + i : 62 + i])
    assert not blocked[np.arange(len(days))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    n = 119
    test_data = data.copy()
    test_data[62 + n :] = 42
    test_vol = vol.copy()
    test_vol[n:] = 0
    for i in range(n):
        np.testing.assert_equal(pick(test_vol[i], sym, test_data[2 + i : 62 + i]), orders[i, 1:])
    out = OUT / f"{p}.npz"
    np.savez(out, orders=orders, vol=vol, blocked=blocked, days=days, symbols=sym, groups=groups)
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen")


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir(exist_ok=True)
    plan = {
        "names": NAMES,
        "primary": "skew",
        "k": [300, 400, 500],
        "target": 0.30,
        "scripts": [
            src.sha(Path(__file__)),
            src.sha(Path(src.__file__)),
            src.sha(Path(diag.__file__)),
        ],
        "inputs": {
            p: [
                src.sha(src.file(5518, p)),
                src.sha(src.file(5353, p)),
                src.sha(src.file(4310, p)),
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
