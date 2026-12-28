"""Test lagged graph response across all eligible stocks."""

import sys
import json
from pathlib import Path
import n13_whiten_graph as graph
import n13_peer_partition as src
import n13_path_symmetry as diag
import numpy as np
import pandas as pd
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5549"
NAMES = "risk repair inverse ordinary leader lag turn middle pure trailing".split()


def select(r, links, v, sym):
    ids = np.flatnonzero(v > 0)
    vol = v[ids]
    tick = sym[ids]
    assert len(r) == 6 and np.isfinite(r[:, ids]).all()
    daily = r - np.nanmedian(r, axis=1, keepdims=True)
    move = daily.reshape(2, 3, -1).sum(1)
    valid = np.isfinite(move).all(0)
    nb = links[:, ids]
    good = (nb >= 0) & valid[nb]
    count = good.sum(2)
    group = np.where(good, move[:, nb], 0).sum(3) / np.maximum(count, 1)
    a = group[0]
    b = a - move[0, ids]
    c = move[1, ids] - group[1]
    joint = np.maximum(0, np.minimum(np.minimum(a, b), c))
    joint[count < 8] = 0
    trailing = np.maximum(0, np.minimum(np.minimum(a[0], b[0]), -c[0]))
    trailing[count[0] < 8] = 0

    def top(s):
        return ids[np.lexsort((tick, -vol, -s))[:500]]

    main = joint[0]
    raw = [
        np.zeros_like(vol),
        main,
        -main,
        joint[1],
        *[np.where(count[0] >= 8, z[0], 0) for z in (a, b, c)],
        main * ((vol > 0.5) & (vol <= 0.75)),
        main,
        trailing,
    ]
    picks = np.stack(
        [top(x if j == 8 else vol + 0.4 * np.clip(x / 0.05, -1, 1)) for j, x in enumerate(raw)]
    )
    return picks, [(count[0] >= 8).sum(), (main > 0).sum(), np.isin(picks[1], ids[main > 0]).sum()]


def freeze(p, plan):
    f = src.file(5518, p)
    assert src.sha(f) == plan["pool"][p] and src.audit(p) == plan["inputs"][p]
    z = np.load(f)
    days, sym, v, blocked, groups = [z[k] for k in ("days", "symbols", "vol", "blocked", "groups")]
    gd, gs, r = graph.price(p)
    np.testing.assert_equal(days, gd)
    np.testing.assert_equal(sym, gs)
    np.testing.assert_equal(blocked, np.load(src.file(5353, p))["ranks"].any(1))
    q = src.file(5548, p)
    assert src.sha(q) == plan["graphs"][p]
    g = np.load(q)
    np.testing.assert_equal(g["days"], days)
    np.testing.assert_equal(g["symbols"], sym)
    links = g["links"]
    assert (
        (links >= -1).all()
        and (links < len(sym)).all()
        and not (links == np.arange(len(sym))[None, None, :, None]).any()
    )
    orders = []
    audit = []
    for i, d in enumerate(days):
        picks, counts = select(r[i + 55 : i + 61], links[i // 20], v[i], sym)
        orders.append(picks)
        audit.append([d, *counts])
        if i % 300 == 0:
            log(p, i, d)
    orders = np.stack(orders)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert not blocked[np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    for i in (913, 401, 119):
        r[i + 61 :] = 999
        t = i // 20 * 20
        past = graph.links(r[t : t + 55], sym, False)
        np.testing.assert_equal(past, links[i // 20])
        np.testing.assert_equal(select(r[i + 55 : i + 61], past, v[i], sym)[0], orders[i])
    df = pd.DataFrame(audit, columns="day valid support selected".split())
    df.to_csv(OUT / f"{p}_audit.csv", index=False)
    target = OUT / f"{p}.npz"
    np.savez(target, orders=orders, vol=v, blocked=blocked, days=days, symbols=sym, groups=groups)
    target.with_suffix(".sha").write_text(src.sha(target))
    log(p, "frozen", df.mean(numeric_only=True).to_dict())


def outside(p):
    f = src.file(4310, p)
    z = np.load(OUT / f"{p}.npz")
    v = z["vol"]
    y = np.load(src.ROOT / "independent500_10" / p / "history.npz")["label"] == 1
    row = np.arange(len(y))[:, None]
    inside = np.zeros_like(y)
    inside[
        row, np.load(f)["orders"][:, src.read(f.parent / "plan.json")["names"].index("steadyTilt")]
    ] = True
    for k in (5537, 5538, 5542, 5544, 5545):
        q = src.file(k, p)
        assert src.sha(q) == q.with_suffix(".sha").read_text()
        inside[row, np.load(q)["orders"][:, 1]] = True
    records = []
    for name, picks in zip(NAMES, z["orders"].transpose(1, 0, 2), strict=True):
        fresh = ~inside[row, picks]
        for band in range(5):
            keep = fresh if band == 0 else fresh & (np.ceil(v[row, picks] * 4) == band)
            hits = (keep & y[row, picks]).sum(1)
            records.append(
                (
                    name,
                    band,
                    keep.sum(1).mean(),
                    hits.mean(),
                    np.nanmean(hits / np.where(y.sum(1) > 0, y.sum(1), np.nan)),
                )
            )
    pd.DataFrame(records, columns="name band fresh gain share".split()).to_csv(
        OUT / f"{p}_outside.csv", index=False
    )


if __name__ == "__main__":
    log(sys.argv)
    cfg = src.read(graph.OUT / "plan.json")
    frozen = graph.OUT / "frozen.py"
    assert src.sha(frozen) == cfg["script"]

    def code(f):
        return [
            a
            for a in f.read_text(encoding="utf-8-sig").splitlines()
            if a.strip() and not a.startswith("# ruff:")
        ]

    assert code(frozen) == code(Path(graph.__file__))
    OUT.mkdir()
    plan = dict(
        inputs=cfg["inputs"],
        pool={p: src.file(5518, p).with_suffix(".sha").read_text() for p in src.PERIODS},
        graphs={p: src.file(5548, p).with_suffix(".sha").read_text() for p in src.PERIODS},
        names=NAMES,
        primary=NAMES[1],
        scripts=[src.sha(Path(x)) for x in [__file__, src.__file__, diag.__file__, graph.__file__]],
        k=[300, 400, 500],
        target=0.3,
    )
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2))
    for p in src.PERIODS:
        freeze(p, plan)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
        outside(p)
