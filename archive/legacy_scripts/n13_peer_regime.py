"""Switch between two frozen lists using only completed paths."""

from pathlib import Path
import os
import sys
import time
import json
import numpy as np
import pandas as pd
import n13_peer_partition as src

OUT = src.ROOT / "independent500_5522"
NAMES = ["risk", "active", "sync", "breadth", "inverse", "three", "positive", "negative"]


def switch(data, vol, old):
    records = []
    result = []
    history = []
    for i, v in enumerate(vol):
        t = i + 61
        ids = np.flatnonzero(v > 0)
        start = data[t - 4, ids, 1] * data[t - 4, ids, 6]
        now = data[t, ids, 3] * data[t, ids, 6]
        yesterday = data[t - 1, ids, 3] * data[t - 1, ids, 6]
        assert (start > 0).all() and (now > 0).all() and (yesterday > 0).all()
        breadth = np.mean(now > 1.03 * start)
        mid = np.median(now / yesterday - 1)
        ref = np.median(history[-60:]) if i >= 20 else np.nan
        history.append(breadth)
        choose = [breadth > ref, breadth <= ref, np.mean(history[-3:]) > ref, mid > 0, mid < 0]
        records.append([breadth, mid, ref, *choose])
        result.append([*old[i], *[old[i, 0 if i < 20 else 1 + int(k)] for k in choose]])
    return np.array(result), pd.DataFrame(
        records, columns=["breadth_T", "median", "prior", *NAMES[3:]]
    )


def freeze(p, hashes):
    f = src.file(5520, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text() == hashes[-1]
    assert src.audit(p) == hashes[:-1]
    z = np.load(f)
    data = np.load(src.ROOT / src.PERIODS[p])["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    names = src.read(f.parent / "plan.json")["names"]
    old = z["orders"][:, [names.index(k) for k in ["risk", "active", "reverse"]]]
    days, vol, blocked = [z[k] for k in ["days", "vol", "blocked"]]
    orders, log = switch(data, vol, old)
    n = 381
    data[n + 61 :] = np.nan
    np.testing.assert_equal(orders[:n], switch(data, vol[:n], old[:n])[0])
    assert not blocked[np.arange(len(days))[:, None, None], orders].any()
    assert orders.min() >= 0 and (np.diff(np.sort(orders, axis=-1), axis=-1) > 0).all()
    log.index = days
    log.to_csv(OUT / f"{p}_choices.csv")
    target = OUT / f"{p}.npz"
    np.savez(
        target,
        orders=orders,
        groups=z["groups"],
        days=days,
        symbols=z["symbols"],
        blocked=blocked,
        vol=vol,
    )
    target.with_suffix(".sha").write_text(src.sha(target))
    print(time.ctime(), p, "frozen", flush=True)


if __name__ == "__main__":
    print(os.getpid(), sys.argv, time.ctime(), flush=True)
    OUT.mkdir()
    inputs = {p: src.audit(p) + [src.sha(src.file(5520, p))] for p in src.PERIODS}
    cfg = dict(
        code=src.sha(Path(__file__)),
        parent=src.sha(Path(src.__file__)),
        inputs=inputs,
        names=NAMES,
        primary="breadth",
        target=0.3,
        k=[300, 400, 500],
    )
    (OUT / "plan.json").write_text(json.dumps(cfg, indent=2))
    for p in inputs:
        freeze(p, inputs[p])
    for p in inputs:
        src.evaluate(p, OUT, NAMES)
        df = pd.read_csv(OUT / f"{p}_daily.csv")
        print(
            p,
            "diagnostic best of two",
            (df[["sync_500", "active_500"]].max(axis=1)).mean(),
            flush=True,
        )
