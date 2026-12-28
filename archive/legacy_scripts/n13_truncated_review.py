"""Matched outer-pool profiles and frozen list outcomes."""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src
import n13_path_symmetry as diag
import n13_truncated_path as exp
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5553"


def union(p, days, v):
    f = src.file(4310, p)
    assert src.sha(f) == src.read(f.with_suffix(".json"))[0]
    a = np.load(f)
    np.testing.assert_equal(a["days"], days)
    rows = np.arange(len(days))[:, None]
    mask = np.zeros(v.shape, bool)
    mask[rows, a["orders"][:, src.read(f.parent / "plan.json")["names"].index("steadyTilt")]] = True
    for k in [5537, 5538, 5542, 5544, 5545]:
        f = src.file(k, p)
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        z = np.load(f)
        np.testing.assert_equal(z["days"], days)
        mask[rows, z["orders"][:, 1]] = True
    assert (v[mask] > 0).all()
    return mask


def profile(p):
    z = np.load(src.file(5554, p))
    days, v = z["days"], z["vol"]
    blocked = np.load(src.file(5353, p))["ranks"].any(1)
    np.testing.assert_equal(z["blocked"], blocked)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"]
    assert np.isin(y, [-1, 0, 1]).all()
    m = np.load(h)["miss"]
    np.testing.assert_equal((y == 1).sum(1), m)
    outside = ~union(p, days, v)
    middle = outside & (v > 0.5) & (v <= 0.75)
    f = src.file(2124, p)
    assert src.sha(f) == src.read(f.with_suffix(".json"))[0]
    stats = np.load(f)["stats"]
    np.testing.assert_equal(v, stats[:, 0])
    scores = np.load(src.file(5552, p))["scores"]
    results = []
    for suffix in ("valid", "all"):
        records = []
        for i, d in enumerate(days):
            ids = np.flatnonzero(middle[i])
            target = y[i, ids] == 1
            ctr = (y[i, ids] == 0) if suffix == "valid" else ~target
            price, amt = stats[i, 1:3, ids].T
            g = (
                (np.ceil((v[i, ids] - 0.5) * 20) - 1) * 9
                + (np.ceil(price * 3) - 1) * 3
                + np.ceil(amt * 3)
                - 1
            ).astype(int)
            assert g.min() >= 0 and g.max() < 45
            feats = scores[i, ids].astype(float)
            sizes = np.bincount(g[ctr], minlength=45)
            means = np.array(
                [np.bincount(g[ctr], weights=q, minlength=45) for q in feats[ctr].T]
            ).T / np.maximum(sizes[:, None], 1)
            ok = target & (sizes[g] >= 3)
            diff = (
                (feats[ok] - means[g[ok]]).mean(0)
                if ok.any()
                else np.full(len(exp.FEATURES), np.nan)
            )
            records.append([d, len(ids), target.sum(), ok.sum(), *diff])
        df = pd.DataFrame(records, columns=["day", "stocks", "hits", "matched", *exp.FEATURES])
        check = pd.read_csv(src.file(5547, p).parent / f"{p}.csv")
        totals = check[check.quartile == 2].groupby("day")[["count", "hits"]].sum()
        np.testing.assert_equal(totals.to_numpy(), df[["stocks", "hits"]].to_numpy())
        df.to_csv(OUT / f"{p}_{suffix}.csv", index=False)
        df.groupby(df.day.str[:4]).mean(numeric_only=True).to_csv(OUT / f"{p}_{suffix}_year.csv")
        log(p, suffix, df.matched.sum() / df.hits.sum(), int((df.matched == 0).sum()))
        results.append(df[exp.FEATURES].add_prefix(f"{p}_{suffix}_"))
    row = np.arange(len(days))[:, None]
    loss = []
    for name, ids in zip(exp.NAMES, z["orders"].transpose(1, 0, 2), strict=True):
        assert not blocked[row, ids].any() and (v[row, ids] > 0).all()
        assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
        hit = y[row, ids] == 1
        for part, mask in [("outside", outside), ("middle", middle)]:
            fresh = mask[row, ids]
            loss.append((name, part, fresh.sum(1).mean(), (fresh & hit).sum(1).mean()))
    pd.DataFrame(loss, columns="name subset count hits".split()).to_csv(
        OUT / f"{p}_fresh.csv", index=False
    )
    return pd.concat(results, axis=1)


if __name__ == "__main__":
    log(sys.argv)
    act = src.read(exp.POOL / "activation.json")
    assert len(act) == 4
    for folder in (exp.POOL, exp.OUT):
        cfg = src.read(folder / "plan.json")
        assert cfg["script"] == src.sha(Path(exp.__file__)) and cfg["names"] == exp.NAMES
        for p in src.PERIODS:
            f = folder / f"{p}.npz"
            assert src.sha(f) == act[str(f)] == f.with_suffix(".sha").read_text()
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(dict(script=src.sha(Path(__file__)), activation=act, seed=5553, tests=36))
    )
    rng = np.random.default_rng(5553)
    means = []
    draws = []
    for p in src.PERIODS:
        table = profile(p)
        means.append(table.mean())
        boot = []
        for b in range(50):
            idx = (rng.integers(len(table), size=(100, 61, 1)) + np.arange(20)) % len(table)
            boot.append(np.nanmean(table.to_numpy()[idx.reshape(100, -1)[:, : len(table)]], axis=1))
        draws.append(np.vstack(boot))
    mean = pd.concat(means)
    residual = np.hstack(draws) - mean.to_numpy()
    sd = residual.std(0, ddof=1)
    critical = np.quantile(np.max(abs(residual / sd), axis=1), 0.95)
    ci = pd.DataFrame(dict(delta=mean, low=mean - critical * sd, high=mean + critical * sd)) * 100
    ci.to_csv(OUT / "simultaneous.csv")
    log(ci)
    for p in src.PERIODS:
        src.evaluate(p, exp.POOL, exp.NAMES)
        diag.changes(p, exp.POOL, exp.NAMES)
