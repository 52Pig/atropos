"""Prospectively fix comparisons; retrospectively count opportunities only."""

import os
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src

OUT = src.ROOT / "independent500_5529"
SOURCES = [
    (4310, "steadyTilt"),
    (5528, "floor"),
    (5527, "combo"),
    (5528, "shock"),
    (5527, "forward"),
]


def inputs(p):
    paths = [src.file(k, p) for k in (4310, 5527, 5528)]
    hashes = [src.sha(f) for f in paths]
    assert hashes[0] == src.read(paths[0].with_suffix(".json"))[0]
    assert hashes[1:] == [f.with_suffix(".sha").read_text() for f in paths[1:]]
    return hashes + [src.sha(f.parent / "plan.json") for f in paths]


def freeze(p, hashes):
    assert inputs(p) == hashes
    panels = {k: np.load(src.file(k, p)) for k in (4310, 5527, 5528)}
    lists = {k: v["orders"] for k, v in panels.items()}
    z = panels[5528]
    vol, sym, days, blocked = [z[k] for k in ("vol", "symbols", "days", "blocked")]
    for v in panels.values():
        np.testing.assert_equal(days, v["days"])
    np.testing.assert_equal(sym, panels[5527]["symbols"])
    np.testing.assert_equal(vol, panels[5527]["vol"])
    arrays = [
        lists[k][:, src.read(src.file(k, p).parent / "plan.json")["names"].index(n)]
        for k, n in SOURCES
    ]
    slots = np.full((len(days), 6, 500), -1, dtype=np.int32)
    for i, v in enumerate(vol):
        if i % 400 == 0:
            print(time.ctime(), p, i, flush=True)
        ids = np.flatnonzero(v > 0)
        fallback = ids[np.lexsort((sym[ids], -v[ids]))]
        seq = np.concatenate(
            [arrays[0][i], np.stack([a[i] for a in arrays[1:]], axis=1).ravel(), fallback]
        )
        order = seq[np.sort(np.unique(seq, return_index=True)[1])[:3000]]
        assert len(order) >= 500 and not blocked[i, order].any() and (v[order[500:]] > 0).all()
        np.testing.assert_equal(order[:500], arrays[0][i])
        slots[i].ravel()[: len(order)] = order
    f = OUT / f"{p}.npz"
    np.savez(f, days=days, slots=slots, symbols=sym)
    f.with_suffix(".sha").write_text(src.sha(f))
    print(p, "frozen", flush=True)


def diagnose(p):
    f = OUT / f"{p}.npz"
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    s = z["slots"]
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    hist = np.load(h)
    y = hist["label"] == 1
    m = hist["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert (m > 0).all()
    filled = s >= 0
    hit = filled & y[np.arange(len(m))[:, None, None], s.clip(min=0)]
    data = []
    for k in range(1, 7):
        n = filled[:, :k].sum(1)
        count = hit[:, :k].sum(1)
        possible = (count > 0).sum(1)
        certain = (count == n).sum(1)
        assert (n > 0).all()
        data.append(
            pd.DataFrame(
                dict(
                    day=z["days"],
                    layers=k - 1,
                    size=n.sum(1),
                    upper=possible / m,
                    auto=certain / m,
                    random=(count / n).sum(1) / m,
                    reach=count.sum(1) / m,
                    control=hit[:, 0].sum(1) / m,
                )
            )
        )
    df = pd.concat(data)
    df.to_csv(OUT / f"{p}_daily.csv", index=False)
    table = df.groupby("layers").mean(numeric_only=True)
    table["required"] = (0.30 - table.auto) / (table.upper - table.auto).replace(0, np.nan)
    table["feasible"] = table.upper >= 0.30
    table.to_csv(OUT / f"{p}_summary.csv")
    print(p, table.to_string(), flush=True)


if __name__ == "__main__":
    print(os.getpid(), sys.argv, time.ctime(), flush=True)
    OUT.mkdir()
    hashes = {p: inputs(p) for p in src.PERIODS}
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(script=src.sha(Path(__file__)), sources=SOURCES, inputs=hashes, target=0.30)
        )
    )
    for p in hashes:
        freeze(p, hashes[p])
    for p in hashes:
        diagnose(p)
