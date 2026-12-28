import sys
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log
from n13_transition_audit import frozen

OUT = src.ROOT / "independent500_5584"


def check(p):
    inputs = src.audit(p)
    old = frozen(5568, p)
    outside = old["votes"] == 0
    days = old["days"]
    ranks = np.load(src.file(5353, p))
    np.testing.assert_equal(days, ranks["days"])
    r = ranks["ranks"]
    assert r.shape[1] == 7 and r.max() <= 100
    blocked = r.any(1)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    assert not (y & blocked).any()
    den = np.where(m > 0, m, np.nan)
    row = np.arange(len(m))[:, None]
    f = src.file(4310, p)
    assert src.sha(f) == src.read(f.with_suffix(".json"))[0]
    z = np.load(f)
    np.testing.assert_equal(days, z["days"])
    ref = z["orders"][:, src.read(f.parent / "plan.json")["names"].index("steadyTilt")]
    control = y[row, ref].sum(1) / den
    delta = {}
    for k in [5581, 5582, 5583]:
        a = frozen(k, p)
        for key in ["days", "vol", "symbols", "blocked"]:
            np.testing.assert_equal(a[key], old[key])
        directory = src.file(k, p).parent
        plan = src.read(directory / "plan.json")
        assert plan["inputs"][p] == inputs + [src.sha(src.file(5568, p))]
        df = pd.read_csv(directory / f"{p}_daily.csv")
        np.testing.assert_equal(df.day.to_numpy(), days)
        np.testing.assert_equal(df.miss.to_numpy(), m)
        np.testing.assert_allclose(df.control, control, atol=1e-13, rtol=0)
        orders = a["orders"]
        assert orders.shape == (len(days), len(plan["names"]), 500)
        assert orders.min() >= 0 and orders.max() < y.shape[1]
        assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
        v = a["vol"]
        for j, n in enumerate(plan["names"]):
            ids = orders[:, j]
            assert not blocked[row, ids].any() and (v[row, ids] > 0).all()
            hit = y[row, ids]
            for size in (300, 400, 500):
                rate = hit[:, :size].sum(1) / den
                np.testing.assert_allclose(rate, df[f"{n}_{size}"], atol=1e-13, rtol=0)
            if n == plan["primary"]:
                delta[f"{p}_{k}"] = rate - control
                log(p, k, len(m), m.sum(), (m == 0).sum(), (outside[row, ids] & hit).sum(1).mean())
    d = pd.DataFrame(delta)
    d.groupby(pd.Series(days).str[:4]).mean().mul(100).to_csv(OUT / f"{p}_annual.csv")
    return d


if __name__ == "__main__":
    OUT.mkdir()
    log(sys.argv)
    rng = np.random.default_rng(5584)
    means = []
    reps = []
    for p in src.PERIODS:
        d = check(p)
        means.append(d.mean())
        blocks = []
        for _ in range(50):
            idx = (rng.integers(len(d), size=(100, 61, 1)) + np.arange(20)) % len(d)
            blocks.append(np.nanmean(d.to_numpy()[idx.reshape(100, -1)[:, : len(d)]], axis=1))
        reps.append(np.vstack(blocks))
    avg = pd.concat(means)
    err = np.hstack(reps) - avg.to_numpy()
    sd = err.std(0, ddof=1)
    crit = np.quantile(np.max(abs(err / sd), 1), 0.95)
    table = pd.DataFrame(dict(delta=avg, lo=avg - crit * sd, hi=avg + crit * sd)) * 100
    table.to_csv(OUT / "intervals.csv")
    log(table)
