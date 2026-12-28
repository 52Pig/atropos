"""N13 offline currency response experiment."""

import json
import n13_fx_audit as audit
import os
import sys
import time
from pathlib import Path

import numpy as np
import n13_peer_partition as src
import pandas as pd
import n13_path_symmetry as diagnostics

OUT = src.ROOT / "independent500_5532"
NAMES = ["risk", "late", "early", "intra", "close", "reverse", "usd", "pure"]


def fx_rates(frame):
    cny, usd, gbp, aud, krw, jpy = np.log(frame[audit.COLUMNS].values).T
    return np.stack([cny - usd, cny - (jpy + krw) / 2, (aud + gbp) / 2 - usd], axis=1)


def exposures(fx, x):
    changes = np.diff(fx, axis=0)
    prior = changes[:-1]
    strength = np.clip(changes[-1] / np.maximum(np.sqrt((prior**2).mean(0)), 1e-12), -2, 2)
    norm = prior - prior.mean(0)
    weights = norm / np.maximum(np.linalg.norm(norm, axis=0), 1e-12) * strength
    c = np.log(x[:, :, 3] * x[:, :, 6])
    o = np.log(x[1:, :, 0] * x[1:, :, 6])

    def response(r):
        d = r - np.median(r, axis=1, keepdims=True)
        d -= d.mean(0)
        return weights.T @ d / np.maximum(np.linalg.norm(d, axis=0), 1e-12)

    gap = response(o - c[:-1])
    intra = response(c[1:] - o)
    total = response(np.diff(c, axis=0))
    delta = (intra - gap).mean(0)
    return [delta, -delta, intra.mean(0), total.mean(0), -total.mean(0), total[0], delta]


def replay(data, vol, symbols, fx):
    orders = np.empty((len(vol), len(NAMES), 500), dtype=np.int32)
    for i, v in enumerate(vol):
        if i % 300 == 0:
            print(time.ctime(), i, len(vol), flush=True)
        ids = np.flatnonzero(v > 0)
        base = v[ids]
        orders[i] = ids[np.lexsort((symbols[ids], -base))[:500]]
        if i < 20 or np.array_equal(fx[i], fx[i - 1]):
            continue
        x = data[i + 41 : i + 61, ids].astype(float)
        signals = exposures(fx[i - 20 : i + 1], x)
        assert np.isfinite(signals).all()
        for j, term in enumerate(signals, 1):
            score = (
                term if j == len(signals) else base + 0.25 * pd.Series(term).rank(pct=True).values
            )
            orders[i, j] = ids[np.lexsort((symbols[ids], -base, -score))[:500]]
    return orders


def freeze(p, hashes):
    rates = audit.OUT / f"{p}.csv"
    assert src.sha(rates) == hashes[-1] == src.read(audit.OUT / "plan.json")["files"][p]
    frame = pd.read_csv(rates)
    assert (frame.used < frame.day).all()
    fx = fx_rates(frame)
    hashes = hashes[:-1]
    f = src.file(5518, p)
    assert src.sha(f) == hashes[-1] == f.with_suffix(".sha").read_text()
    assert src.audit(p) == hashes[:-1]
    z = np.load(f)
    panel = np.load(src.ROOT / src.PERIODS[p])
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    days, symbols, vol, blocked = [z[k] for k in ("days", "symbols", "vol", "blocked")]
    np.testing.assert_equal(days, panel["days"])
    np.testing.assert_equal(symbols, panel["symbols"])
    np.testing.assert_equal(blocked, np.load(src.file(5353, p))["ranks"].any(1))
    np.testing.assert_equal(days, frame.day.to_numpy())
    orders = replay(data, vol, symbols, fx)
    assert (np.diff(np.sort(orders, axis=-1), axis=-1) > 0).all()
    assert not blocked[np.arange(len(days))[:, None, None], orders].any()
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    n = 101
    fx[n:] = np.nan
    data[61 + n :] = np.nan
    np.testing.assert_equal(orders[:n], replay(data, vol[:n], symbols, fx))
    target = OUT / f"{p}.npz"
    np.savez(
        target,
        orders=orders,
        groups=z["groups"],
        days=days,
        symbols=symbols,
        blocked=blocked,
        vol=vol,
    )
    target.with_suffix(".sha").write_text(src.sha(target))
    print(time.ctime(), p, "frozen", flush=True)


if __name__ == "__main__":
    print(os.getpid(), sys.argv, time.ctime(), flush=True)
    OUT.mkdir()
    inputs = {
        p: src.audit(p) + [src.sha(src.file(5518, p)), src.sha(audit.OUT / f"{p}.csv")]
        for p in src.PERIODS
    }
    cfg = dict(
        code=src.sha(Path(__file__)),
        diagnostics=src.sha(Path(diagnostics.__file__)),
        parent=src.sha(Path(src.__file__)),
        inputs=inputs,
        names=NAMES,
        primary="late",
        target=0.30,
        k=[300, 400, 500],
    )
    (OUT / "plan.json").write_text(json.dumps(cfg, indent=2))
    for p in inputs:
        freeze(p, inputs[p])
    for p in inputs:
        src.evaluate(p, OUT, NAMES)
        diagnostics.changes(p, OUT, NAMES)
