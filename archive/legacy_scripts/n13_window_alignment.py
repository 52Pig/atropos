"""N13 5704. Long moving-average alignment and compression release, frozen before labels."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5704"
NAMES = "risk complete available ma144 range60 position up20 wide amount".split()
WINDOWS = (12, 144, 169, 288, 338, 576, 676)


def clean(a):
    return np.where(np.isfinite(a) & (a > 0), a, np.nan)


def features(data):
    high, low, close, amount, adj = [clean(data[:, :, k].astype(float)) for k in (1, 2, 3, 5, 6)]
    c = close * adj
    total = np.zeros_like(c)
    count = np.zeros_like(c)
    for w in WINDOWS:
        ma = pd.DataFrame(c).rolling(w).mean().values
        count += np.isfinite(ma)
        total += c > ma
        if w == 144:
            gap = c / ma - 1
    top = pd.DataFrame(high * adj).rolling(60).max().shift().values
    bottom = pd.DataFrame(low * adj).rolling(60).min().shift().values
    positive = pd.DataFrame(c).diff()
    amp = (high - low) / pd.DataFrame(close).shift().values
    amt = pd.DataFrame(amount)
    return [
        np.where(count == 7, total / 7, np.nan),
        total / np.where(count > 0, count, np.nan),
        gap,
        np.log(top / bottom),
        (c - bottom) / np.where(top > bottom, top - bottom, np.nan),
        (positive > 0).where(positive.notna()).rolling(20).sum().values,
        -pd.DataFrame(np.where(np.isfinite(amp) & (amp >= 0), amp < 0.03, np.nan))
        .rolling(10)
        .sum()
        .values,
        (amt.rolling(5).median().shift(1) / amt.rolling(20).median().shift(6)).values,
    ]


def freeze(p):
    log(p, "start")
    f = src.file(5518, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    days, sym, vol, blocked, groups = [
        z[k] for k in ("days", "symbols", "vol", "blocked", "groups")
    ]
    b = np.load(src.file(5353, p))
    np.testing.assert_equal(days, b["days"])
    np.testing.assert_equal(blocked, b["ranks"].any(1))
    panel = np.load(src.ROOT / src.PERIODS[p])
    np.testing.assert_equal(panel["days"], days)
    np.testing.assert_equal(panel["symbols"], sym)
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        np.testing.assert_equal(days, bj["days"])
        assert len(np.unique(bj["allcol"])) == len(bj["allcol"])
        data[61:, bj["allcol"], :7] = bj["combined"]
    orders = np.empty((len(days), len(NAMES), 500), dtype=np.int32)
    orders[:, 0] = z["orders"][:, 0]
    raw = features(data)
    t = len(data) - 100
    sample = data[:, ::31].copy()
    sample[t + 1 :] = 123
    for orig, test in zip(raw, features(sample), strict=True):
        np.testing.assert_allclose(orig[: t + 1, ::31], test[: t + 1], equal_nan=True)
    price = clean(sample[:, :, 3].astype(float)) * clean(sample[:, :, 6].astype(float))
    np.testing.assert_allclose(
        raw[2][t, ::31], price[t] / price[t - 143 : t + 1].mean(0) - 1, equal_nan=True
    )
    eligible = vol > 0
    assert not (eligible & blocked).any()
    coverage = {}
    for j, x in enumerate(raw, 1):
        vals = np.where(eligible, x[61:], np.nan)
        good = np.isfinite(vals)
        coverage[NAMES[j]] = good.sum(1) / eligible.sum(1)
        ranks = pd.DataFrame(vals).rank(axis=1, method="average", pct=True).values
        scores = vol + 0.25 * np.nan_to_num(ranks - 0.5)
        for i, v in enumerate(vol):
            ids = np.flatnonzero(eligible[i])
            orders[i, j] = ids[np.lexsort((sym[ids], -v[ids], -scores[i, ids]))[:500]]
        log(p, NAMES[j], coverage[NAMES[j]].mean())
    pd.DataFrame(coverage, index=days).to_csv(OUT / f"{p}_coverage.csv")
    assert not blocked[np.arange(len(days))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    out = OUT / f"{p}.npz"
    np.savez(out, orders=orders, vol=vol, blocked=blocked, days=days, symbols=sym, groups=groups)
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen")


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir(exist_ok=False)
    plan = {
        "names": NAMES,
        "primary": "complete",
        "k": [300, 400, 500],
        "target": 0.30,
        "scripts": [
            src.sha(Path(__file__)),
            src.sha(Path(src.__file__)),
            src.sha(Path(diag.__file__)),
        ],
        "audit": {p: src.audit(p) for p in src.PERIODS},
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
