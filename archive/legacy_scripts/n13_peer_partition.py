"""N13 offline peer partition experiment. No label inputs in freeze()."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("output/recall_pipeline/n13_current_7_route_2021_2025")
PERIODS = {"recent": "discovery06/panel.npz", "early": "discovery23/early.npz"}
OUT = ROOT / "independent500_5518"
NAMES = ["risk", "p32", "p64", "p128", "reverse"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def file(k, p):
    return ROOT / f"independent500_{k}" / f"{p}.npz"


def partition(r, sym):
    valid = np.isfinite(r).sum(0) >= 50
    x = r - np.nanmedian(r[:, valid], axis=1, keepdims=True)
    x = np.where(np.isfinite(x), x, 0)
    x -= x.mean(0)
    norm = np.linalg.norm(x, axis=0)
    keep = np.flatnonzero(valid & (norm > 1e-8))
    x[:, keep] /= norm[keep]
    groups = [keep]
    for _ in range(7):
        children = []
        for ids in groups:
            a = x[:, ids]
            a -= a.mean(1, keepdims=True)
            pc = np.linalg.eigh(a @ a.T)[1][:, -1]
            pc *= np.sign(pc[np.argmax(abs(pc))])
            order = ids[np.lexsort((sym[ids], pc @ a))]
            children.extend(np.array_split(order, 2))
        groups = children
    code = np.full(len(sym), 128, np.uint8)
    for j, ids in enumerate(groups):
        code[ids] = j
    return code


def peer(g, delta):
    num = np.bincount(g, weights=delta)[g] - delta
    den = np.bincount(g)[g] + 9
    return num / den


def replay(days, sym, r, vol):
    orders = np.empty((len(days), len(NAMES), 500), np.int32)
    groups = np.empty(vol.shape, np.uint8)
    for i, d in enumerate(days):
        t = i + 61
        if i % 10 == 0:
            code = partition(r[t - 60 : t - 5], sym)
        groups[i] = code
        ids = np.flatnonzero(vol[i] > 0)
        assert len(ids) >= 500
        a = r[t - 6 : t, ids]
        assert np.isfinite(a).all()
        a -= np.median(a, axis=1, keepdims=True)
        delta = (a[3:].sum(0) > 0).astype(float) - (a[:3].sum(0) > 0).astype(float)
        g = code[ids]
        tilts = [np.where(g == 128, 0, peer(g // k, delta)) for k in (4, 2, 1)]
        for j, u in enumerate([0, *tilts, -tilts[1]]):
            score = vol[i, ids] + 0.4 * u
            orders[i, j] = ids[np.lexsort((sym[ids], -score))[:500]]
        if i % 200 == 0:
            print(d, time.ctime(), flush=True)
    return orders, groups


def audit(p):
    panel = ROOT / PERIODS[p]
    paths = [panel, file(5353, p), ROOT / "independent500_10" / p / "features.npz", file(2124, p)]
    if p == "recent":
        paths.append(file("974b", p))
    hashes = list(map(sha, paths))
    assert hashes[:3] == read(file(5516, p).parent / "plan.json")["inputs"][p]
    for j in range(3, len(paths)):
        assert hashes[j] == read(paths[j].with_suffix(".json"))[0]
    meta = read(paths[3].with_suffix(".json"))[2]
    assert hashes[0] == meta[1] and hashes[2] == meta[0]
    if p == "recent":
        assert hashes[4] in meta
    return hashes


def freeze(p, hashes):
    assert hashes == audit(p)
    panel = np.load(ROOT / PERIODS[p])
    days, sym, data = [panel[k] for k in ("days", "symbols", "data")]
    assert np.array_equal(sym, np.load(ROOT / "independent500_10" / p / "features.npz")["sym"])
    b = np.load(file(5353, p))
    ranks = b["ranks"]
    assert ranks.shape == (len(days), 7, len(sym)) and ranks.max() <= 100
    blocked = ranks.any(1)
    z = np.load(file(2124, p))
    assert np.array_equal(days, z["days"]) and np.array_equal(days, b["days"])
    vol = z["stats"][:, 0].copy()
    if p == "recent":
        bj = np.load(file("974b", p))
        assert np.array_equal(days, bj["days"])
        data[61:, bj["allcol"], :7] = bj["combined"]
    assert not (blocked & (vol > 0)).any()
    assert (data[61:, :, 4][vol > 0] > 0).all()
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.diff(np.log(data[:, :, 3] * data[:, :, 6]), axis=0)
    r[~np.isfinite(r)] = np.nan
    orders, groups = replay(days, sym, r, vol)
    assert (np.diff(np.sort(orders, axis=-1), axis=-1) > 0).all()
    assert not blocked[np.arange(len(days))[:, None, None], orders].any()
    n = 119
    r[n + 60 :] = 42
    vol2 = vol.copy()
    vol2[n:] = 0
    test, group = replay(days[:n], sym, r, vol2[:n])
    np.testing.assert_equal(orders[:n], test)
    np.testing.assert_equal(groups[:n], group)
    f = OUT / f"{p}.npz"
    np.savez(f, orders=orders, groups=groups, days=days, symbols=sym, blocked=blocked, vol=vol)
    f.with_suffix(".sha").write_text(sha(f))


def cross(g, y, perm):
    # Retrospective association only. No identifiers or candidates exported.
    halves = np.array_split(perm, 2)
    total = 0.0
    for left, right in (halves, halves[::-1]):
        n = np.bincount(g[left], minlength=129)
        h = np.bincount(g[left], weights=y[left], minlength=129)
        prior = (h + 10 * y[left].mean()) / (n + 10)
        n = np.bincount(g[right], minlength=129)
        h = np.bincount(g[right], weights=y[right], minlength=129)
        order = np.argsort(-prior, kind="stable")
        cap = np.clip(250 - n[order].cumsum() + n[order], 0, n[order])
        total += np.dot(cap, h[order] / np.maximum(n[order], 1))
    return total


def evaluate(p, out=OUT, names=NAMES):
    f = out / f"{p}.npz"
    assert sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    days, orders, groups, vol = [z[k] for k in ("days", "orders", "groups", "vol")]
    h = ROOT / "independent500_10" / p / "history.npz"
    assert sha(h) == read(h.with_suffix(".json"))["digest"]
    y, m = [np.load(h)[k] for k in ("label", "miss")]
    hit = y == 1
    assert np.array_equal(hit.sum(1), m) and not (z["blocked"] & (y >= 0)).any()
    ref = file(4310, p)
    assert sha(ref) == read(ref.with_suffix(".json"))[0]
    ctrl = np.load(ref)
    assert np.array_equal(ctrl["days"], days)
    base = ctrl["orders"][:, read(ref.parent / "plan.json")["names"].index("steadyTilt")]
    rows = np.arange(len(days))[:, None]
    inside = np.zeros_like(hit)
    inside[rows, base] = True
    denom = np.where(m > 0, m, np.nan)
    daily = pd.DataFrame(dict(day=days, miss=m, control=(inside & hit).sum(1) / denom))
    rng = np.random.default_rng(5518)
    assoc = []
    for i in range(len(days)):
        ids = np.flatnonzero(vol[i] > 0)
        perm = rng.permutation(len(ids))
        assoc.append([cross(groups[i, ids] // k, hit[i, ids], perm) for k in (4, 2, 1)])
    for k, values in zip((32, 64, 128), np.array(assoc).T):
        daily[f"diagnostic_{k}"] = values / denom
    bands = []
    tier = np.ceil(vol * 10).astype(int)
    for j in range(11):
        outside = (tier == j) & ~inside
        lost = (hit & outside).sum(1)
        bands.append([j, outside.sum(1).mean(), lost.mean(), np.nanmean(lost / denom)])
    pd.DataFrame(bands, columns=["decile", "outside", "missed", "share"]).to_csv(
        out / f"{p}_bands.csv", index=False
    )
    take = (rng.integers(len(m), size=(2000, 61, 1)) + np.arange(20)) % len(m)
    take = take.reshape(2000, -1)[:, : len(m)]
    summary = []
    for j, name in enumerate(names):
        for k in (300, 400, 500):
            selected = orders[:, j, :k]
            count = hit[rows, selected].sum(1)
            q = count / denom
            daily[f"{name}_{k}"] = q
            change = q - hit[rows, base[:, :k]].sum(1) / denom
            diff = q - daily[f"risk_{k}"].to_numpy()
            summary.append(
                [
                    name,
                    k,
                    np.nanmean(q),
                    count.mean(),
                    count.mean() / k,
                    np.nanmean(change),
                    *np.nanquantile(np.nanmean(change[take], 1), [0.025, 0.975]),
                    np.nanmean(diff),
                    *np.nanquantile(np.nanmean(diff[take], 1), [0.025, 0.975]),
                ]
            )
    daily.to_csv(out / f"{p}_daily.csv", index=False)
    daily.groupby(daily.day.str[:4]).mean(numeric_only=True).to_csv(out / f"{p}_annual.csv")
    result = pd.DataFrame(
        summary,
        columns="name k rate hits precision vs4310 low high vsrisk lowrisk highrisk".split(),
    )
    result.to_csv(out / f"{p}_summary.csv", index=False)
    print(
        p,
        (m == 0).sum(),
        daily.mean(numeric_only=True).iloc[:5],
        result[result.k == 500].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    print(os.getpid(), sys.argv, time.ctime(), flush=True)
    OUT.mkdir()
    inputs = {p: audit(p) for p in PERIODS}
    plan = dict(
        code=sha(Path(__file__)),
        names=NAMES,
        primary="p64",
        seed=5518,
        inputs=inputs,
        budgets=[300, 400, 500],
        target=0.30,
    )
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2))
    for p in PERIODS:
        freeze(p, inputs[p])
    for p in PERIODS:
        evaluate(p)
