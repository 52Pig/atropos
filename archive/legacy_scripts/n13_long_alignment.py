"""N13 5703. Long moving-average alignment and compression release, frozen before labels."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5703"
NAMES = "risk anti_compression ma_alignment range60 positive20 amount_trend recovery alignment_combo".split()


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
    assert a.shape[0] >= 60
    valid = np.isfinite(a).all((0, 2)) & (a > 0).all((0, 2))
    if valid.sum() < 500:
        fallback = ids[np.lexsort((sym[ids], -v[ids]))[:500]]
        return np.stack([fallback] * len(NAMES[1:]))
    a = a[:, valid]
    c = a[:, :, 3] * a[:, :, 6]
    ret = np.diff(np.log(c), axis=0)
    amp = np.log(np.maximum(a[:, :, 1], 1e-12) / np.maximum(a[:, :, 2], 1e-12))
    anti_compression = -np.sum(amp[-10:] < 0.03, axis=0)
    ma_windows = (12, 144, 169, 288, 338, 576, 676)
    ma_parts = [c[-1] / np.mean(c[-w:], axis=0) - 1 for w in ma_windows if c.shape[0] >= w]
    ma_alignment = (
        np.sum(np.stack(ma_parts) > 0, axis=0) if ma_parts else np.full(c.shape[1], np.nan)
    )
    lo60 = np.min(c[-61:-1], axis=0)
    hi60 = np.max(c[-61:-1], axis=0)
    range60 = np.log(np.maximum(hi60, 1e-12) / np.maximum(lo60, 1e-12))
    positive20 = np.sum(ret[-20:] > 0, axis=0)
    amount = a[:, :, 4]
    amount_trend = np.log(
        np.maximum(np.median(amount[-5:], axis=0), 1e-12)
        / np.maximum(np.median(amount[-25:-5], axis=0), 1e-12)
    )
    recovery = (c[-1] - lo60) / np.maximum(hi60 - lo60, 1e-8)
    alignment_combo = 0.5 * ma_alignment + 0.25 * range60 + 0.25 * recovery
    raw = np.column_stack(
        [
            anti_compression,
            ma_alignment,
            range60,
            positive20,
            amount_trend,
            recovery,
            alignment_combo,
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
        orders[i, 1:] = pick(vol[i], sym, data[max(0, 61 + i - 676) : 62 + i])
    assert not blocked[np.arange(len(days))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    n = 119
    test_data = data.copy()
    test_data[62 + n :] = 42
    test_vol = vol.copy()
    test_vol[n:] = 0
    for i in range(n):
        np.testing.assert_equal(
            pick(test_vol[i], sym, test_data[max(0, 61 + i - 676) : 62 + i]), orders[i, 1:]
        )
    out = OUT / f"{p}.npz"
    np.savez(out, orders=orders, vol=vol, blocked=blocked, days=days, symbols=sym, groups=groups)
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen")


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir(exist_ok=True)
    plan = {
        "names": NAMES,
        "primary": "ma_alignment",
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
