"""Recompute migration statistics from frozen inputs."""

from pathlib import Path
import sys
import pandas as pd
import numpy as np
import n13_peer_partition as s
from n13_separate_runs import inputs
from n13_minute_phase import log

OUT = s.ROOT / "independent500_5652"


def run(p, rng):
    z, x, _, _, base = inputs(p)
    h = s.ROOT / "independent500_10" / p / "history.npz"
    assert s.sha(h) == s.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = y.sum(1)
    assert m.min() > 0
    np.testing.assert_equal(m, np.load(h)["miss"])
    for k, script in [(5650, "outer_migration"), (5651, "migration_value")]:
        f = s.file(k, p)
        assert s.sha(f) == f.with_suffix(".sha").read_text()
        plan = s.read(f.parent / "plan.json")
        assert s.sha(Path(__file__).with_name("n13_" + script + ".py")) == plan["script"]
        np.testing.assert_equal(np.load(f)["days"], z["days"])
    f0 = s.file(5650, p)
    a = np.load(f0)
    g = a["g"]
    assert ((g < 0) | (x[:, 0] > 0)).all()
    orig = pd.read_csv(f0.parent / f"{p}_daily.csv", index_col=0)
    for name, q in zip(
        ["twenty_vol", "accel_activity"], a["q"][:, [7, 16]].transpose(1, 0, 2), strict=True
    ):
        valid = np.isfinite(q)
        assert (g[valid] >= 0).all()

        def means(mask):
            row, col = np.nonzero(mask)
            key = row * 90 + g[row, col]
            n = np.bincount(key, minlength=90 * len(m))
            sums = np.bincount(key, weights=q[row, col], minlength=len(n))
            return n.reshape(-1, 90), (sums / np.maximum(n, 1)).reshape(-1, 90)

        pos, a1 = means(valid & y)
        neg, a2 = means(valid & ~y)
        weight = pos * (neg > 0)
        count = weight.sum(1)
        diff = ((a1 - a2) * weight).sum(1) / np.where(count > 0, count, np.nan)
        np.testing.assert_allclose(diff, orig[name], atol=1e-7)
        log(p, name, np.nanmean(diff))
    a = np.load(f)
    o = a["orders"]
    rows = np.arange(len(m))[:, None]
    assert o.shape == (len(m), len(plan["names"]), 500) and o.min() >= 0
    assert (np.diff(np.sort(o, axis=2), axis=2) > 0).all()
    assert (x[:, 0][np.arange(len(m))[:, None, None], o] > 0).all()
    assert not z["blocked"][np.arange(len(m))[:, None, None], o].any()
    daily = pd.read_csv(f.parent / f"{p}_daily.csv", dtype={"day": str})
    np.testing.assert_equal(daily.day.to_numpy(), z["days"])
    np.testing.assert_equal(daily.miss, m)
    changes = pd.read_csv(f.parent / f"{p}_changes.csv", index_col=0)
    table = pd.read_csv(f.parent / f"{p}_summary.csv").set_index(["name", "k"])
    hits = {"control": y[rows, base].sum(1)}
    ref = np.zeros_like(y)
    ref[rows, base] = True
    for name, part in zip(plan["names"], o.transpose(1, 0, 2), strict=True):
        for k in (300, 400, 500):
            score = y[rows, part[:, :k]].sum(1)
            np.testing.assert_allclose(score / m, daily[f"{name}_{k}"], atol=1e-12)
            np.testing.assert_allclose(
                [(score / m).mean(), score.mean() / k], table.loc[(name, k), ["rate", "precision"]]
            )
        hits[name] = score
        inc = (y[rows, part] & ~ref[rows, part]).sum(1)
        loss = hits["control"] - score + inc
        np.testing.assert_allclose([inc.mean(), loss.mean()], changes.loc[name, ["gain", "loss"]])
        if name in ("both", "activity", "stable", "reverse", "outer"):
            np.testing.assert_equal(base[:, :400], part[:, :400])
            assert (g[rows, part[:, 400:]] >= 0).all()
    diffs = {}
    for key in ("control", "outer", "reverse"):
        change = hits["both"] - hits[key]
        diffs[key + "_rate"] = change / m
        diffs[key + "_hits"] = change
    mat = pd.DataFrame(diffs)
    mat.to_csv(OUT / f"{p}_daily.csv", index=False)
    ix = (rng.integers(len(m), size=(4000, 61, 1)) + np.arange(20)) % len(m)
    samples = mat.to_numpy()[ix.reshape(4000, -1)[:, : len(m)]].mean(1)
    return mat.add_prefix(p + "_").mean(), samples - mat.mean().to_numpy()


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    rng = np.random.default_rng(5652)
    stats, boot = zip(*(run(p, rng) for p in s.PERIODS), strict=True)
    values = pd.concat(stats)
    draws = np.column_stack(boot)
    sd = draws.std(0)
    width = sd * np.quantile(abs(draws / sd).max(1), 0.95)
    result = pd.DataFrame(dict(mean=values, low=values - width, high=values + width))
    result.to_csv(OUT / "summary.csv")
    log(result.to_string())
