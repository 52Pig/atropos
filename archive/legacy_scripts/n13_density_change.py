import sys

import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_silent_path import grouping

import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5637"
NAMES = "risk normalize reverse current absolute crossing pure old".split()


def inputs(p):
    files = {k: src.file(k, p) for k in (4310, 5568, 5589, 5222, 5353, 2124)}
    for k in (4310, 5222, 5568, 5589):
        f = files[k]
        assert src.sha(f) == (
            src.read(f.with_suffix(".json"))[0]
            if k in (4310, 5222)
            else f.with_suffix(".sha").read_text()
        )
    a = {k: np.load(f) for k, f in files.items()}
    z = a[5568]
    for t in a.values():
        np.testing.assert_equal(t["days"], z["days"])
        if "symbols" in t:
            np.testing.assert_equal(t["symbols"], z["symbols"])
    x = a[2124]["stats"]
    h = a[5222]["ranks"].astype(np.int32)
    r = a[5353]["ranks"]
    np.testing.assert_equal(np.where((h > 0) & (h <= 100), h, 0), r[:, 6])
    np.testing.assert_equal(z["blocked"], r.any(1))
    np.testing.assert_equal(z["vol"], x[:, 0])
    g = a[5589]["g"]
    np.testing.assert_equal(g, np.where(x[:, 0] > 0, grouping(x, h), -1))
    base = a[4310]["orders"][
        :, src.read(files[4310].parent / "plan.json")["names"].index("steadyTilt")
    ]
    assert (np.take_along_axis(g, base, axis=1) >= 0).all()
    return z, x, h, g, base


def within(x, groups):
    df = pd.DataFrame(x)
    return df.groupby(groups).rank(pct=True).to_numpy() - 0.5


def select(i, v, sym, path):
    ids = np.flatnonzero(v > 0)
    base = v[ids]
    window = path[max(0, i - 17) : i + 1, ids]
    old = window[:-3]
    num = np.isfinite(old).sum(0)
    history = np.nansum(old, axis=0) / np.maximum(1, num)
    recent = window[-3:].mean(0)
    ok = (num >= 10) & np.isfinite(recent)
    main = history - recent
    cross = np.where((history > 0) & (recent < 0), main, 0.0)
    raw = np.column_stack([main, -main, -recent, abs(main), cross, main, -history])
    raw[~ok] = np.nan
    scores = within(raw, np.ceil(base * 20))
    scores = base + 0.2 * np.nan_to_num(scores.T)
    scores[5] = np.where(ok, main, -2) if ok.sum() >= 500 else base
    return np.stack([ids[np.lexsort((sym[ids], -base, -score))[:500]] for score in scores])


def freeze(p):
    z, x, h, g, base = inputs(p)
    sym = z["symbols"]
    v = z["vol"]
    f = src.file(5636, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    source = np.load(f)
    for key in ["days", "symbols", "vol", "blocked"]:
        np.testing.assert_equal(source[key], z[key])
    rarity = source["rarity"]
    np.testing.assert_equal(np.isfinite(rarity), v > 0)
    path = np.full(v.shape, np.nan)
    orders = np.empty((len(g), len(NAMES), 500), dtype=np.int32)
    orders[:, 0] = z["orders"][:, 0]
    for i, row in enumerate(v):
        if i % 300 == 0:
            log(p, i)
        ids = row > 0
        path[i, ids] = within(rarity[i, ids], np.ceil(row[ids] * 20)).ravel()
        orders[i, 1:] = select(i, row, sym, path)
    path[600:] = 0.5
    for i in range(600):
        np.testing.assert_equal(orders[i, 1:], select(i, v[i], sym, path))
    assert not np.array_equal(orders[600, 1:], select(600, v[600], sym, path))
    assert not z["blocked"][np.arange(len(g))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    out = OUT / f"{p}.npz"
    np.savez(
        out, orders=orders, **{k: z[k] for k in ["vol", "blocked", "days", "symbols", "groups"]}
    )
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen")


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary="normalize",
                script=src.sha(Path(__file__)),
                inputs={
                    p: src.audit(p)
                    + [src.sha(src.file(k, p)) for k in (4310, 5568, 5589, 5222, 5636)]
                    for p in src.PERIODS
                },
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
