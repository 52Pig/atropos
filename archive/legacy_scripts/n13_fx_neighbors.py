"""N13 offline FX path neighbors experiment."""

import json
from n13_currency import fx_rates
import n13_fx_audit as audit
import os
import sys
import time
from pathlib import Path

import numpy as np
import n13_peer_partition as src
import pandas as pd
import n13_path_symmetry as diagnostics

OUT = src.ROOT / "independent500_5534"
NAMES = ["risk", "near", "inverse", "contrast", "shift", "pure"]


def completed(x, v):
    ok = (v > 0) & np.isfinite(x).all(axis=(0, 2)) & (x > 0).all(axis=(0, 2))
    out = np.full(v.size, np.nan, dtype=float)
    a = x[:, ok, :].astype(float)
    event = a[-1, :, 3] * a[-1, :, 6] > 1.03 * a[0, :, 1] * a[0, :, 6]
    band = np.ceil(v[ok] * 10).astype(int)
    counts = np.bincount(band)[band]
    avg = np.bincount(band, weights=event.astype(float))[band] / counts
    out[ok] = (event - avg) / max(event.mean(), 0.05)
    return out


def neighbors(fx, hist, i, offset):
    dates = np.arange(max(25, i - 257), i - 5)
    idx = np.r_[dates, i] - offset
    change = fx[idx] - fx[idx - 5]
    scale = np.maximum(change[:-1].std(0), 1e-9)
    distance = (((change[:-1] - change[-1]) / scale) ** 2).sum(1)

    def aggregate(sign):
        mask = np.ones(i + 6, dtype=bool)
        chosen = []
        for d in dates[np.lexsort((-dates, sign * distance))]:
            if mask[d]:
                chosen.append(d)
                mask[d - 4 : d + 5] = False
                if len(chosen) == 12:
                    break
        z = hist[chosen]
        assert max(chosen) <= i - 6 and len(chosen) == 12
        return np.nansum(z, axis=0) / (8 + np.isfinite(z).sum(0))

    return aggregate(1), aggregate(-1)


def replay(data, vol, symbols, fx):
    orders = np.empty((len(vol), len(NAMES), 500), dtype=np.int32)
    hist = np.full(vol.shape, np.nan, dtype=float)
    for i, v in enumerate(vol):
        if i % 300 == 0:
            print(time.ctime(), i, len(vol), flush=True)
        ids = np.flatnonzero(v > 0)
        base = v[ids]
        orders[i] = ids[np.lexsort((symbols[ids], -base))[:500]]
        if i >= 6:
            hist[i - 6] = completed(data[i + 56 : i + 61, :, :7], vol[i - 6])
        if i < 140:
            continue
        a, b = neighbors(fx, hist, i, 0)
        c, d = neighbors(fx, hist, i, 20)
        for j, raw in enumerate([a, -a, a - b, c - d, a - b], 1):
            term = raw[ids]
            score = term if j == 5 else base + 0.2 * (pd.Series(term).rank(pct=True).values - 0.5)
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
    n = 227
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
        fx_code=src.sha(Path(__file__).with_name("n13_currency.py")),
        diagnostics=src.sha(Path(diagnostics.__file__)),
        parent=src.sha(Path(src.__file__)),
        inputs=inputs,
        names=NAMES,
        primary="contrast",
        target=0.30,
        k=[300, 400, 500],
    )
    (OUT / "plan.json").write_text(json.dumps(cfg, indent=2))
    for p in inputs:
        freeze(p, inputs[p])
    for p in inputs:
        src.evaluate(p, OUT, NAMES)
        diagnostics.changes(p, OUT, NAMES)
