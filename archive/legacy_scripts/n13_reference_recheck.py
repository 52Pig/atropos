import sys
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5585"


def check(p):
    src.audit(p)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    r = np.load(src.file(5353, p))
    days = r["days"]
    ranks = r["ranks"]
    assert ranks.shape[1] == 7 and ranks.max() <= 100
    blocked = ranks.any(1)
    assert not (y & blocked).any()
    den = np.where(m > 0, m, np.nan)
    row = np.arange(len(m))[:, None]
    cols = {}
    for k in [4310, 5258, 4908]:
        f = src.file(k, p)
        assert src.sha(f) == src.read(f.with_suffix(".json"))[0]
        z = np.load(f)
        np.testing.assert_equal(z["days"], days)
        orders = z["orders"]
        names = src.read(f.parent / "plan.json")["names"]
        assert orders.shape == (len(days), len(names), 500)
        for j, name in enumerate(names):
            if k == 4310 and name != "steadyTilt":
                continue
            a = orders[:, j]
            assert a.min() >= 0 and a.max() < y.shape[1] and (np.diff(np.sort(a)) > 0).all()
            assert not blocked[row, a].any()
            cols[f"{p}_{k}_{name}"] = y[row, a].sum(1) / den
    x = pd.DataFrame(cols)
    diff = x.iloc[:, 1:].sub(x.iloc[:, 0], axis=0)
    annual = diff.groupby(pd.Series(days).str[:4]).mean() * 100
    annual.to_csv(OUT / f"{p}_annual.csv")
    log(p, len(m), m.sum(), x.iloc[:, 0].mean(), x.mean().nlargest(4).to_dict())
    return diff, x.mean().iloc[1:]


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    rng = np.random.default_rng(5585)
    means = []
    reps = []
    rates = []
    for p in src.PERIODS:
        df, rate = check(p)
        rates.append(rate)
        means.append(df.mean())
        blocks = []
        for _ in range(50):
            idx = (rng.integers(len(df), size=(100, 61, 1)) + np.arange(20)) % len(df)
            blocks.append(np.nanmean(df.to_numpy()[idx.reshape(100, -1)[:, : len(df)]], axis=1))
        reps.append(np.vstack(blocks))
    avg = pd.concat(means)
    err = np.hstack(reps) - avg.to_numpy()
    sd = err.std(0, ddof=1)
    use = sd > 1e-12
    crit = np.quantile(np.max(abs(err[:, use] / sd[use]), axis=1), 0.95)
    table = (
        pd.DataFrame(dict(rate=pd.concat(rates), delta=avg, lo=avg - crit * sd, hi=avg + crit * sd))
        * 100
    )
    table.to_csv(OUT / "intervals.csv")
    log(table.nlargest(4, "delta"))
