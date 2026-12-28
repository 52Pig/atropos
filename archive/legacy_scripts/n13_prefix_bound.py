"""Retrospective capacity constraints. No candidate generation."""

import os
import sys
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
import n13_peer_partition as src


def bounds(m, b, avail, k):
    cap = np.minimum(avail, k)
    assert (m > 0).all()
    target = 0.30 * len(m) - (b / m).sum()
    ceiling = ((b + cap) / m).mean()
    if ceiling < 0.30:
        return ceiling, np.nan, np.nan
    low, high = 0.0, 1.0
    for _ in range(45):
        mid = (low + high) / 2
        if (np.minimum(cap, k * mid) / m).sum() >= target:
            high = mid
        else:
            low = mid
    idx = np.argsort(m)
    gains = (cap / m)[idx]
    before = np.cumsum(gains) - gains
    need = np.clip(target - before, 0, gains) * m[idx]
    assert abs((need / m[idx]).sum() - target) < 1e-7
    return ceiling, high, need.sum() / (len(m) * k)


def run(p):
    print(p, time.ctime(), flush=True)
    ref = src.file(4310, p)
    mask = src.file(5525, p)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    assert src.sha(mask) == mask.with_suffix(".sha").read_text()
    assert src.sha(ref) == src.read(ref.with_suffix(".json"))[0]
    z = np.load(mask)
    pool = z["vol"] > 0
    np.testing.assert_equal(np.load(ref)["days"], z["days"])
    orders = np.load(ref)["orders"][
        :, src.read(ref.parent / "plan.json")["names"].index("steadyTilt")
    ]
    rows = np.arange(len(orders))[:, None]
    assert (np.diff(np.sort(orders, axis=1), axis=1) > 0).all()
    assert not z["blocked"][rows, orders].any()
    pool[rows, orders] = False
    assert pool.sum(1).min() >= 500
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    avail = (pool & y).sum(1)
    records = []
    for k in [50, 100, 150, 200, 300, 400, 500]:
        b = y[rows, orders[:, : 500 - k]].sum(1)
        records.append([k, (b / m).mean(), *bounds(m, b, avail, k)])
    table = pd.DataFrame(
        records, columns=["swap", "retained", "ceiling", "daily_cap", "minimum_pooled"]
    )
    table.to_csv(out / f"{p}.csv", index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    print(os.getpid(), sys.argv, time.ctime(), flush=True)
    out = src.ROOT / "independent500_5526"
    out.mkdir()
    (out / "plan.json").write_text(
        json.dumps(dict(code=src.sha(Path(__file__)), control=4310, pool=5525, target=0.30))
    )
    for p in src.PERIODS:
        run(p)
