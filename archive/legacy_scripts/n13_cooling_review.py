"""Reconcile all cooling swaps and block-bootstrap the paired comparisons."""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import n13_peer_partition as s
from n13_minute_phase import log
from n13_separate_runs import inputs

OUT = s.ROOT / "independent500_5659"


def check(p, rng):
    z, x, _, _, base = inputs(p)
    valid = x[:, 0] > 0
    ranks = np.load(s.file(5353, p))["ranks"]
    assert not (valid & ranks.any(1)).any()
    ref = np.zeros_like(valid)
    rows = np.arange(len(base))[:, None]
    ref[rows, base] = True
    h = s.ROOT / "independent500_10" / p / "history.npz"
    assert s.sha(h) == s.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = y.sum(1)
    np.testing.assert_equal(m, np.load(h)["miss"])
    assert m.min() > 0
    groups = np.load(s.file(5655, p))["group"] // 2
    counts = {"control": (ref & y).sum(1)}
    for k, kind in [(5657, "seats"), (5658, "pairs")]:
        f = s.file(k, p)
        plan = s.read(f.parent / "plan.json")
        assert s.sha(Path(__file__).with_name(f"n13_cooling_{kind}.py")) == plan["script"]
        assert s.sha(f) == f.with_suffix(".sha").read_text()
        assert plan["inputs"][p] == s.audit(p) + [
            s.sha(s.file(j, p)) for j in (4310, 5568, 5589, 5222, 5655)
        ]
        a = np.load(f)
        for key in ("days", "symbols", "blocked", "vol"):
            np.testing.assert_equal(a[key], z[key])
        daily = pd.read_csv(f.parent / f"{p}_daily.csv", dtype={"day": str})
        np.testing.assert_equal(daily.day.to_numpy(), z["days"])
        np.testing.assert_equal(daily.miss, m)
        np.testing.assert_allclose(daily.control, counts["control"] / m, atol=1e-12)
        changes = pd.read_csv(f.parent / f"{p}_changes.csv", index_col=0)
        for name, o in zip(plan["names"], a["orders"].transpose(1, 0, 2), strict=True):
            assert o.min() >= 0 and valid[rows, o].all() and o.shape == base.shape
            if k == 5658 and name != "risk":
                fac = 3 if name == "volatility" else 1
                np.testing.assert_equal(groups[rows, o] // fac, groups[rows, base] // fac)
            chosen = np.zeros_like(ref)
            for start, end in [(0, 300), (300, 400), (400, 500)]:
                chosen[rows, o[:, start:end]] = True
                assert (chosen.sum(1) == end).all()
                hits = (y & chosen).sum(1)
                np.testing.assert_allclose(hits / m, daily[f"{name}_{end}"], atol=1e-12)
            added = chosen & ~ref
            lost = ref & ~chosen
            gain = (added & y).sum(1)
            loss = (lost & y).sum(1)
            np.testing.assert_equal(added.sum(1), lost.sum(1))
            np.testing.assert_equal(gain - loss, hits - counts["control"])
            np.testing.assert_allclose(
                [added.sum(1).mean(), gain.mean(), loss.mean()],
                changes.loc[name, ["swaps", "gain", "loss"]],
            )
            counts[f"{k}_{name}"] = hits
        log(p, k, len(plan["names"]) * 3)
    data = {}
    for name in ("control", "5657_both", "5658_reverse"):
        change = counts["5658_matched"] - counts[name]
        data[name + "_hits"] = change
        data[name + "_rate"] = change / m
    d = pd.DataFrame(data, index=z["days"])
    d.to_csv(OUT / f"{p}_daily.csv")
    d.groupby(d.index.str[:4]).mean().to_csv(OUT / f"{p}_annual.csv")
    ix = (rng.integers(len(m), size=(4000, 61, 1)) + np.arange(20)) % len(m)
    samples = d.to_numpy()[ix.reshape(4000, -1)[:, : len(m)]].mean(1)
    return d.add_prefix(p + "_").mean(), samples - d.mean().to_numpy()


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    rng = np.random.default_rng(5659)
    estimates, draws = zip(*(check(p, rng) for p in s.PERIODS), strict=True)
    mu = pd.concat(estimates)
    mat = np.column_stack(draws)
    scale = mat.std(0)
    rad = scale * np.quantile(np.max(np.abs(mat / scale), axis=1), 0.95)
    report = pd.DataFrame(dict(mean=mu, lo=mu - rad, hi=mu + rad))
    report.to_csv(OUT / "summary.csv")
    log(report.to_string())
