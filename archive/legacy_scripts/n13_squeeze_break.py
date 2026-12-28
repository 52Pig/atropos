"""N13 5699. Price compression and range re-expansion, frozen before labels."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5699"
NAMES = "risk squeeze reclaim expansion base_break balanced combined".split()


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
    work_ids = ids[valid]
    a = a[:, valid]
    c = a[:, :, 3] * a[:, :, 6]
    o = a[:, :, 0] * a[:, :, 6]
    h = a[:, :, 1] * a[:, :, 6]
    l = a[:, :, 2] * a[:, :, 6]
    amount = a[:, :, 4]
    ret = np.diff(np.log(c), axis=0)
    vol20 = np.std(ret[-20:], axis=0)
    vol60 = np.std(ret, axis=0)
    vol_ratio = vol20 / np.maximum(vol60, 1e-8)
    prior20 = c[-21:-1]
    lo20 = np.min(prior20, axis=0)
    hi20 = np.max(prior20, axis=0)
    med20 = np.median(prior20, axis=0)
    width20 = np.log(np.maximum(hi20, 1e-12) / np.maximum(lo20, 1e-12))
    position = (c[-1] - lo20) / np.maximum(hi20 - lo20, 1e-8)
    amount_ratio = amount[-1] / np.maximum(np.median(amount[-21:-1], axis=0), 1e-8)
    intraday_range = np.log(np.maximum(h[-1], 1e-12) / np.maximum(l[-1], 1e-12))
    prior_range = np.median(
        np.log(np.maximum(h[-21:-1], 1e-12) / np.maximum(l[-21:-1], 1e-12)), axis=0
    )
    range_ratio = intraday_range / np.maximum(prior_range, 1e-8)
    body = (c[-1] - o[-1]) / np.maximum(h[-1] - l[-1], 1e-8)
    current_return = ret[-1]
    trend60 = np.log(c[-1] / np.maximum(c[0], 1e-12))
    not_chased = 1.0 - np.clip(position, 0, 1)
    squeeze = -vol_ratio + 0.25 * not_chased + 0.20 * np.clip(np.log(amount_ratio), -2, 2)
    reclaim = -np.abs(position - 0.62) + 0.30 * np.clip(
        current_return / np.maximum(vol60, 1e-8), -3, 3
    )
    expansion = (
        np.clip(np.log(range_ratio), -2, 2)
        + 0.35 * np.clip(np.log(amount_ratio), -2, 2)
        + 0.25 * body
    )
    base_break = np.clip((c[-1] - med20) / np.maximum(hi20 - lo20, 1e-8), -1, 1) - 0.35 * np.clip(
        position - 0.85, 0, 1
    )
    balanced = (
        -np.abs(position - 0.70) - 0.35 * vol_ratio + 0.20 * np.clip(np.log(amount_ratio), -2, 2)
    )
    raw = np.column_stack(
        [
            squeeze,
            reclaim,
            expansion,
            base_break,
            balanced,
            0.5 * squeeze + 0.5 * base_break + 0.2 * trend60,
        ]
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
        "primary": "squeeze",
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
