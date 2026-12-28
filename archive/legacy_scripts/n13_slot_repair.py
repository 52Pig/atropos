"""N13 offline slot competition experiment."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import n13_peer_partition as src
import pandas as pd
import n13_path_symmetry as diagnostics

OUT = src.ROOT / "independent500_5530"
NAMES = ["risk", "repair", "trend", "down", "up", "pure", "slotrisk", "retain"]


def replay(data, vol, symbols, slots):
    orders = np.empty((len(vol), len(NAMES), 500), dtype=np.int32)
    cols = np.arange(500)
    for i, v in enumerate(vol):
        if i % 400 == 0:
            print(time.ctime(), i, len(vol), flush=True)
        ids = np.flatnonzero(v > 0)
        orders[i, 0] = ids[np.lexsort((symbols[ids], -v[ids]))[:500]]
        picks = slots[i]
        assert (picks >= 0).all() and (v[picks] > 0).all()
        x = data[i + 41 : i + 62, picks].astype(float)
        c = x[..., 3] * x[..., 6]
        o = x[1:, ..., 0] * x[1:, ..., 6]
        assert np.isfinite(c).all() and np.isfinite(o).all() and (c > 0).all() and (o > 0).all()
        g = np.log(o / c[:-1])
        r = np.log(c[1:] / o)
        weight = np.minimum(abs(g), abs(r))
        denom = abs(g).sum(0) + 0.02
        repair = -(weight * np.sign(g * r)).sum(0) / denom
        down = (weight * (g * r < 0) * -np.sign(g)).sum(0) / denom
        base = v[picks]
        for j, score in enumerate(
            [
                base + 0.4 * repair,
                base - 0.4 * repair,
                base + 0.4 * down,
                base - 0.4 * down,
                repair,
                base,
            ],
            1,
        ):
            orders[i, j] = picks[score.argmax(0), cols]
        orders[i, -1] = picks[0]
    return orders


def freeze(p, hashes):
    slotfile = src.file(5529, p)
    assert src.sha(slotfile) == hashes[-1] == slotfile.with_suffix(".sha").read_text()
    frozen = np.load(slotfile)
    slots = frozen["slots"][:, :3]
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
    np.testing.assert_equal(days, frozen["days"])
    np.testing.assert_equal(symbols, frozen["symbols"])
    orders = replay(data, vol, symbols, slots)
    assert (np.diff(np.sort(orders, axis=-1), axis=-1) > 0).all()
    assert not blocked[np.arange(len(days))[:, None, None], orders].any()
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    n = 101
    data[61 + n :] = np.nan
    np.testing.assert_equal(orders[:n], replay(data, vol[:n], symbols, slots[:n]))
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
        p: src.audit(p) + [src.sha(src.file(5518, p)), src.sha(src.file(5529, p))]
        for p in src.PERIODS
    }
    cfg = dict(
        code=src.sha(Path(__file__)),
        diagnostics=src.sha(Path(diagnostics.__file__)),
        parent=src.sha(Path(src.__file__)),
        inputs=inputs,
        names=NAMES,
        primary="repair",
        target=0.30,
        k=[300, 400, 500],
    )
    (OUT / "plan.json").write_text(json.dumps(cfg, indent=2))
    for p in inputs:
        freeze(p, inputs[p])
    for p in inputs:
        src.evaluate(p, OUT, NAMES)
        diagnostics.changes(p, OUT, NAMES)
        summary = pd.read_csv(OUT / f"{p}_summary.csv")
        scope = pd.read_csv(src.file(5529, p).parent / f"{p}_summary.csv").iloc[2]
        rates = summary[(summary.k == 500) & (summary.name != "risk")].copy()
        rates["mixed"] = (rates.rate - scope.auto) / (scope.upper - scope.auto)
        assert rates.mixed.between(0, 1).all()
        rates.to_csv(OUT / f"{p}_mixed.csv", index=False)
