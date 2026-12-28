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

OUT = src.ROOT / "independent500_5550"
NAMES = "risk forward back negative net unfiltered ordinary pure uniform strength".split()


def weights(x, links):
    # x ends at update - 1. Last j is update - 6.
    x = x[-132:]
    a = np.clip((x[:-6] + x[1:-5]) / 0.04, -1, 1).T.copy()
    b = np.clip((x[3:-3] + x[4:-2] + x[5:-1] + x[6:]) / 0.06, -1, 1).T.copy()
    assert a.shape == b.shape
    dest = np.zeros((2, *links.shape))
    half = a.shape[1] // 2
    for k, idx in enumerate(links):
        for start in range(0, len(idx), 256):
            sl = slice(start, start + 256)
            nb = idx[sl]
            effect = a[nb] * b[sl, None] - a[sl, None] * b[nb]
            valid = np.isfinite(effect)
            effect[~valid] = 0
            n = valid.sum(2)
            m = valid[:, :, :half].sum(2)
            left = effect[:, :, :half].sum(2) / np.maximum(m, 1)
            right = effect[:, :, half:].sum(2) / np.maximum(n - m, 1)
            keep = (nb >= 0) & (n >= 60)
            stable = keep & (left * right > 0)
            dest[0, k, sl] = np.where(stable, np.sign(left) * np.minimum(abs(left), abs(right)), 0)
            dest[1, k, sl] = np.where(keep, effect.sum(2) / np.maximum(n, 1), 0)
    return dest


def select(x, links, w, v, sym):
    ids = np.flatnonzero(v > 0)
    base = v[ids]
    tick = sym[ids]
    nb = links[:, ids]
    value = np.clip(x.sum(0)[nb] / 0.04, -1, 1)
    ok = (nb >= 0) & np.isfinite(value)
    value[~ok] = 0

    def score(weight, g=0):
        z = np.maximum(weight[ids], 0) * ok[g]
        return (z * value[g]).sum(1) / (z.sum(1) + 0.2)

    pos = score(w[0, 0])
    neg = score(-w[0, 0])
    terms = [
        0,
        pos,
        neg,
        -pos,
        pos - neg,
        score(w[1, 0]),
        score(w[0, 1], 1),
        pos,
        value[0].sum(1) / np.maximum(ok[0].sum(1), 1),
        np.maximum(w[0, 0, ids], 0).mean(1),
    ]

    def top(s):
        return ids[np.lexsort((tick, -base, -s))[:500]]

    picks = np.stack([top(q if j == 7 else base + 0.5 * q) for j, q in enumerate(terms)])
    return picks, [ok[0].any(1).sum(), (pos != 0).sum(), np.isin(picks[1], ids[pos != 0]).sum()]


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
    r -= np.nanmedian(r, axis=1, keepdims=True)
    orders = []
    audit = []
    for i, d in enumerate(days):
        if i % 20 == 0:
            w = weights(r[: i + 60], links[i // 20])
        picks, counts = select(r[i + 59 : i + 61], links[i // 20], w, v[i], sym)
        orders.append(picks)
        audit.append([d, *counts])
        if i % 300 == 0:
            log(p, i, d)
    orders = np.stack(orders)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert not blocked[np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    for i in (913, 401, 119):
        original = graph.price(p)[2]
        r[i + 61 :] = 999
        t = i // 20 * 20
        past = graph.links(original[t : t + 55], sym, False)
        np.testing.assert_equal(past, links[i // 20])
        np.testing.assert_equal(
            select(r[i + 59 : i + 61], past, weights(r[: t + 60], past), v[i], sym)[0], orders[i]
        )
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
        df = pd.read_csv(OUT / f"{p}_daily.csv")
        diff = df.forward_500.to_numpy() - df.back_500.to_numpy()
        take = (
            np.random.default_rng(5550).integers(len(df), size=(2000, 61, 1)) + np.arange(20)
        ) % len(df)
        boot = np.nanmean(diff[take.reshape(2000, -1)[:, : len(df)]], axis=1)
        log(p, "forward-back", np.nanmean(diff), np.quantile(boot, [0.025, 0.975]))
