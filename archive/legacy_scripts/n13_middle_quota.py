"""Evaluate fixed replacement slots without any execution-time label access."""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_minute_phase import log
from n13_truncated_review import union

OUT = src.ROOT / "independent500_5555"
LIMIT = src.ROOT / "independent500_5556"
NAMES = "risk conditional reverse raw volatility roundtrip half full".split()
QUOTAS = [100, 100, 100, 100, 100, 250, 500]


def relative(g, x):
    df = pd.DataFrame(dict(g=g, x=x))
    rank = df.groupby("g").x.rank(method="average").to_numpy()
    size = np.bincount(g)[g]
    return np.where(size < 3, 0.5, (rank - 0.5) / size)


def insert(base, extra, n):
    seq = np.arange(1, 501)
    keep = (seq * n // 500) > ((seq - 1) * n // 500)
    picks = np.empty_like(base)
    picks[keep] = extra[:n]
    picks[~keep] = base[: 500 - n]
    return picks


def freeze(p):
    q = src.file(5554, p)
    act = src.read(q.parent / "activation.json")
    f = src.file(5552, p)
    for path in [q, f]:
        assert src.sha(path) == act[str(path)]
    z = np.load(q)
    days, sym, v, blocked, groups = [z[k] for k in ("days", "symbols", "vol", "blocked", "groups")]
    np.testing.assert_equal(blocked, np.load(src.file(5353, p))["ranks"].any(1))
    scores = np.load(f)["scores"]
    stats = np.load(src.file(2124, p))["stats"]
    assert src.audit(p) == src.read(q.parent / "plan.json")["inputs"][p][1:]
    np.testing.assert_equal(stats[:, 0], v)
    mid = (v > 0.5) & (v <= 0.75) & ~union(p, days, v)
    ref = src.file(4310, p)
    ctrl = np.load(ref)["orders"][
        :, src.read(ref.parent / "plan.json")["names"].index("steadyTilt")
    ]
    orders = np.empty((len(days), len(NAMES), 500), np.int32)
    orders[:, 0] = z["orders"][:, 0]
    for i, day in enumerate(days):
        if i % 400 == 0:
            log(p, day)
        ids = np.flatnonzero(mid[i])
        assert len(ids) > 0
        vol = v[i, ids]
        price, amt = stats[i, 1:3, ids].T
        g = (
            (np.ceil((vol - 0.5) * 20) - 1) * 9
            + (np.ceil(price * 3) - 1) * 3
            + np.ceil(amt * 3)
            - 1
        ).astype(int)
        assert g.min() >= 0 and g.max() < 45
        raw = scores[i, ids, -1]
        rel = relative(g, raw)
        terms = [rel, -rel, raw, vol, relative(g, scores[i, ids, 0]), rel, rel]
        for j, (r, k) in enumerate(zip(terms, QUOTAS, strict=True), 1):
            extra = ids[np.lexsort((sym[ids], -vol, -r))]
            orders[i, j] = insert(ctrl[i], extra, min(k, len(ids)))
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    assert not blocked[np.arange(len(days))[:, None, None], orders].any()
    assert (v[np.arange(len(days))[:, None, None], orders] > 0).all()
    target = OUT / f"{p}.npz"
    np.savez(
        target,
        orders=orders,
        vol=v,
        blocked=blocked,
        days=days,
        symbols=sym,
        groups=groups,
        mid=mid,
        ctrl=ctrl,
    )
    target.with_suffix(".sha").write_text(src.sha(target))
    log(p, "frozen", mid.sum(1).min(), mid.sum(1).mean())


def test(p):
    z = np.load(OUT / f"{p}.npz")
    mid, ctrl, order = [z[k] for k in ("mid", "ctrl", "orders")]
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    denom = np.where(m > 0, m, np.nan)
    row = np.arange(len(y))[:, None]
    n = mid.sum(1)
    available = (mid & y).sum(1)
    slots = np.minimum(n[:, None], np.arange(501))
    prefix = np.column_stack([np.zeros(len(y)), np.cumsum(y[row, ctrl], axis=1)])
    retained = prefix[row, 500 - slots]
    best = (retained + np.minimum(slots, available[:, None])) / denom[:, None]
    expected = (retained + slots * available[:, None] / n[:, None]) / denom[:, None]
    pd.DataFrame(
        dict(k=np.arange(501), bound=np.nanmean(best, 0), random=np.nanmean(expected, 0))
    ).to_csv(LIMIT / f"{p}_bound.csv", index=False)
    out = {}
    rates = {}
    records = []
    for j, (name, k) in enumerate(zip(NAMES[1:], QUOTAS, strict=True), 1):
        chosen = order[:, j]
        inside = mid[row, chosen]
        np.testing.assert_equal(inside.sum(1), slots[:, k])
        np.testing.assert_equal((~inside & y[row, chosen]).sum(1), retained[:, k])
        add = (inside & y[row, chosen]).sum(1)
        lost = prefix[:, -1] - retained[:, k]
        rates[name] = (retained[:, k] + add) / denom
        out[f"{p}_{name}_base"] = rates[name] - best[:, 0]
        out[f"{p}_{name}_random"] = rates[name] - expected[:, k]
        records.append(
            [
                name,
                slots[:, k].mean(),
                add.mean(),
                lost.mean(),
                add.sum() / slots[:, k].sum(),
                np.nanmean(rates[name]),
                np.nanmean(best[:, k]),
                np.nanmean(expected[:, k]),
            ]
        )
    out[p + "_direction"] = rates["conditional"] - rates["reverse"]
    tab = pd.DataFrame(records, columns="name slots gain loss incoming rate bound random".split())
    log(p, tab)
    tab.to_csv(LIMIT / f"{p}_quota.csv", index=False)
    df = pd.DataFrame(out)
    df.groupby(pd.Series(z["days"]).str[:4]).mean().mul(100).to_csv(LIMIT / f"{p}_annual_pp.csv")
    return df


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    LIMIT.mkdir()
    plan = dict(
        script=src.sha(Path(__file__)),
        names=NAMES,
        quotas=QUOTAS,
        primary=NAMES[1],
        k=[300, 400, 500],
        target=0.30,
        source=src.read(src.file(5554, "recent").parent / "activation.json"),
    )
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2))
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        f = OUT / f"{p}.npz"
        assert src.sha(f) == f.with_suffix(".sha").read_text()
    rng = np.random.default_rng(5556)
    means = []
    draws = []
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
        df = test(p)
        means.append(df.mean())
        boot = []
        for j in range(50):
            take = (rng.integers(len(df), size=(100, 61, 1)) + np.arange(20)) % len(df)
            boot.append(np.nanmean(df.to_numpy()[take.reshape(100, -1)[:, : len(df)]], axis=1))
        draws.append(np.vstack(boot))
    mean = pd.concat(means)
    err = np.hstack(draws) - mean.to_numpy()
    sd = err.std(0, ddof=1)
    q = np.quantile(np.max(abs(err / sd), axis=1), 0.95)
    ci = pd.DataFrame(dict(delta=mean, low=mean - q * sd, high=mean + q * sd)) * 100
    ci.to_csv(LIMIT / "simultaneous_pp.csv")
    log("done", len(ci))
