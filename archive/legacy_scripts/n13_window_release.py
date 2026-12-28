import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_silent_path import grouping

import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5631"
NAMES = "risk release inverse negative typical stale pure lower".split()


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


def pick(x, sym, w):
    ids = np.flatnonzero(x[0] > 0)
    a = w[:, ids, :7].astype(float)
    assert len(a) == 21 and np.isfinite(a).all() and (a > 0).all()
    v = x[0, ids]
    adj = a[:, :, 3] * a[:, :, 6]
    r = adj[1:] / adj[:-1] - 1
    r -= np.median(r, axis=1, keepdims=True)
    tail = r[1:-1] + r[2:]
    all3 = tail + r[:-2]

    def move(x, y, level=0.1):
        return np.clip(x - level, 0, 0.1) - np.clip(y - level, 0, 0.1)

    delta = move(all3, tail)
    main = delta[-1]
    scores = (
        pd.DataFrame(
            np.stack(
                [
                    main,
                    -main,
                    move(-all3[-1], -tail[-1]),
                    delta.mean(0),
                    delta[-2],
                    main,
                    move(all3[-1], tail[-1], 0.05),
                ],
                1,
            )
        )
        .rank(pct=True)
        .to_numpy()
        .T
    )
    scores = v + 0.5 * scores
    scores[5] = main
    return np.stack([ids[np.lexsort((sym[ids], -v, -score))[:500]] for score in scores]), ids[
        main > 0
    ]


def freeze(p):
    z, x, h, g, base = inputs(p)
    sym = z["symbols"]
    panel = np.load(src.ROOT / src.PERIODS[p])
    np.testing.assert_equal(panel["days"], z["days"])
    np.testing.assert_equal(panel["symbols"], sym)
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    orders = np.empty((len(g), len(NAMES), 500), dtype=np.int32)
    orders[:, 0] = z["orders"][:, 0]
    flag = np.zeros_like(z["blocked"])
    for i in range(len(g)):
        if i % 200 == 0:
            log(p, i)
        orders[i, 1:], selected = pick(x[i], sym, data[41 + i : 62 + i])
        flag[i, selected] = True
        if i in (0, 250, 650, 900):
            np.testing.assert_equal(
                orders[i, 1:], pick(x[: i + 1][-1], sym, data[: 62 + i][-21:])[0]
            )
    assert not z["blocked"][np.arange(len(g))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    out = OUT / f"{p}.npz"
    np.savez(
        out,
        orders=orders,
        flag=flag,
        base=base,
        **{k: z[k] for k in ["vol", "blocked", "days", "symbols", "groups"]},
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
                primary="release",
                script=src.sha(Path(__file__)),
                inputs={
                    p: src.audit(p) + [src.sha(src.file(k, p)) for k in (4310, 5568, 5589, 5222)]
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
        z = np.load(OUT / f"{p}.npz")
        active = z["flag"]
        raw = active.sum(1)
        active[np.arange(len(raw))[:, None], z["base"]] = False
        hist = src.ROOT / "independent500_10" / p / "history.npz"
        assert src.sha(hist) == src.read(hist.with_suffix(".json"))["digest"]
        y = np.load(hist)["label"] == 1
        hits = np.take_along_axis(y, z["base"], axis=1).sum(1)
        extra = (active & y).sum(1)
        log(
            p,
            "scope",
            raw.mean(),
            active.sum(1).mean(),
            extra.mean(),
            np.mean(np.minimum(500, hits + extra) / y.sum(1)),
        )
