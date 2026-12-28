"""N13 5702. Cross-sectional momentum rank velocity, frozen before labels."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5702"
NAMES = "risk rank5 rank20 accel5 accel20 cross recovery stable combined".split()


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
    ret = np.diff(np.log(c), axis=0)
    m5 = np.log(c[5:] / np.maximum(c[:-5], 1e-12))
    m20 = np.log(c[20:] / np.maximum(c[:-20], 1e-12))
    rank5 = pd.DataFrame(m5).rank(axis=1, pct=True, method="average").to_numpy() - 0.5
    rank20 = pd.DataFrame(m20).rank(axis=1, pct=True, method="average").to_numpy() - 0.5
    r5 = rank5[-1]
    r20 = rank20[-1]
    accel5 = r5 - rank5[-11]
    accel20 = r20 - rank20[-11]
    cross = r5 - r20
    recovery = r5 * (0.5 - np.abs(r20))
    stable = (rank5[-1] - rank5[-6]) - (rank5[-6] - rank5[-11])
    raw = np.column_stack(
        [r5, r20, accel5, accel20, cross, recovery, stable, 0.5 * accel5 + 0.5 * cross]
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
        "primary": "rank5",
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
