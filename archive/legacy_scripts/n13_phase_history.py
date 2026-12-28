"""Lagged completed-path frequencies for historical minute states."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import n13_peer_partition as src

OUT = src.ROOT / "independent500_5538"
NAMES = ["risk", "joint", "inverse", "short", "long", "phase", "shift", "pure"]


def states(x):
    result = []
    for w, n in [(5, 3), (20, 12)]:
        hist = x[-w:, :, :5]
        count = np.isfinite(hist[:, :, 0]).sum(0)
        valid = (count >= n) & np.isfinite(hist[-1, :, 0])
        state = np.full((3, x.shape[1]), -1, np.int8)
        if valid.any():
            avg = np.nansum(hist[:, valid], axis=0) / count[valid, None]
            thirds = np.ceil(pd.DataFrame(avg).rank(pct=True).values * 3).astype(np.int8) - 1
            p, q, d, r, lag = thirds.T
            state[:, valid] = np.array([3 * p + r, 3 * lag + d, 3 * q + r])
        result.extend(state)
    return np.stack(result)


def observe(x, vol, amt, bins):
    ok = (vol > 0) & np.isfinite(x).all((0, 2)) & (x > 0).all((0, 2))
    a = x[:, ok].astype(float)
    event = (a[4, :, 3] * a[4, :, 6] > 1.03 * a[0, :, 1] * a[0, :, 6]).astype(float)
    group = 5 * (np.ceil(vol[ok] * 10).astype(int) - 1) + np.ceil(amt[ok] * 5).astype(int) - 1
    assert group.min() >= 0 and group.max() < 50
    residual = (event - np.bincount(group, weights=event)[group] / np.bincount(group)[group]) / max(
        0.05, event.mean()
    )
    result = []
    for cat in bins[:, ok]:
        valid = cat >= 0
        idx = cat[valid]
        result.append(
            np.bincount(idx, weights=residual[valid], minlength=9)
            / (50 + np.bincount(idx, minlength=9))
        )
    return np.stack(result)


def replay(days, sym, v, panel, amt, price, control):
    orders = np.repeat(control[:, None, :], len(NAMES), axis=1)
    hist = np.zeros((len(days), 6, 9))
    available = []
    recent = []
    for i, day in enumerate(days):
        if i % 300 == 0:
            print(time.ctime(), "history", day, i, flush=True)
        current = states(panel[max(0, i - 19) : i + 1])
        recent.append(current)
        if i >= 6:
            j = i - 6
            hist[j] = observe(price[62 + j : 67 + j, :, :7], v[j], amt[j], recent.pop(0))
        start = max(i - 257, 0)
        stop = i - 5
        if stop - start < 60:
            continue
        roll = hist[start:stop].mean(0)
        ids = np.flatnonzero(v[i] > 0)
        c = current[:, ids]
        by = np.where(c >= 0, roll[np.arange(6)[:, None], c], 0)
        short = (by[0] + by[1]) / 2
        long = (by[3] + by[4]) / 2
        joint = (short + long) / 2
        phase = (by[0] + by[3]) / 2
        shift = (by[2] + by[5]) / 2
        base = v[i, ids]
        available.append([day, len(ids), np.sum((c >= 0).all(0)), joint.std()])
        for k, t in enumerate([joint, -joint, short, long, phase, shift, joint], 1):
            score = t if k == 7 else base + np.clip(2 * t, -0.25, 0.25)
            orders[i, k] = ids[np.lexsort((sym[ids], -base, -score))[:500]]
    return orders, available


def freeze(p, z, days, sym, vol, blocked, panel):
    stats = np.load(src.file(2124, p))
    np.testing.assert_equal(days, stats["days"])
    amount = stats["stats"][:, 2].copy()
    raw = np.load(src.ROOT / src.PERIODS[p])
    np.testing.assert_equal(days, raw["days"])
    np.testing.assert_equal(sym, raw["symbols"])
    data = raw["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    control = z["orders"][:, 0]
    orders, coverage = replay(days, sym, vol, panel, amount, data, control)
    assert (orders >= 0).all() and (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    assert not blocked[np.arange(len(days))[:, None, None], orders].any()
    n = 306
    data[n + 61 :] = np.nan
    amount[n:] = np.nan
    salted = panel.copy()
    salted[n:] = 1e5
    np.testing.assert_equal(
        orders[:n], replay(days[:n], sym, vol, salted, amount, data, control[:n])[0]
    )
    pd.DataFrame(coverage, columns=["day", "pool", "complete", "std"]).to_csv(
        OUT / f"{p}_coverage.csv", index=False
    )
    target = OUT / f"{p}.npz"
    np.savez(
        target, days=days, orders=orders, symbols=sym, blocked=blocked, groups=z["groups"], vol=vol
    )
    target.with_suffix(".sha").write_text(src.sha(target))
    print(time.ctime(), "frozen", p, flush=True)


def register(cfg):
    OUT.mkdir()
    extended = dict(cfg, history=src.sha(Path(__file__)), names=NAMES, primary=NAMES[1])
    (OUT / "plan.json").write_text(json.dumps(extended, indent=2))
