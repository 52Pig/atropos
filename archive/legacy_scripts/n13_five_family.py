from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as s
from n13_minute_phase import log

OUT = s.ROOT / "independent500_5667"


def run(p):
    ref = s.file(4310, p)
    assert s.sha(ref) == s.read(ref.with_suffix(".json"))[0]
    z = np.load(ref)
    base = z["orders"][:, s.read(ref.parent / "plan.json")["names"].index("steadyTilt")]
    blocked = np.load(s.file(5353, p))["ranks"].any(1)
    h = s.ROOT / "independent500_10" / p / "history.npz"
    assert s.sha(h) == s.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert not (y & blocked).any() and m.min() > 0
    n = len(m)
    row = np.arange(n)[:, None]
    series = {}
    for k in [5661, 5662, 5663, 5665, 5666]:
        f = s.file(k, p)
        assert s.sha(f) == f.with_suffix(".sha").read_text()
        a = np.load(f)
        np.testing.assert_equal(a["days"], z["days"])
        np.testing.assert_equal(a["blocked"], blocked)
        orders = a["orders"]
        names = s.read(f.parent / "plan.json")["names"]
        daily = pd.read_csv(f.parent / f"{p}_daily.csv")
        np.testing.assert_equal(daily.miss.values, m)
        for name, idx in zip(names, orders.transpose(1, 0, 2), strict=True):
            assert idx.shape == (n, 500) and not blocked[row, idx].any()
            assert (np.diff(np.sort(idx, axis=1), axis=1) > 0).all()
            for limit in (300, 400, 500):
                r = y[row, idx[:, :limit]].sum(1) / m
                np.testing.assert_allclose(r, daily[f"{name}_{limit}"], atol=1e-12)
                if name != "risk":
                    series[f"{k}_{name}_{limit}"] = r - y[row, base[:, :limit]].sum(1) / m
    df = pd.DataFrame(series, index=z["days"])
    df.groupby(df.index.str[:4]).mean().to_csv(OUT / f"{p}_years.csv")
    rng = np.random.default_rng(5667)
    w = np.empty((4000, n))
    for i in range(len(w)):
        ids = (rng.integers(n, size=((n + 19) // 20, 1)) + np.arange(20)) % n
        w[i] = np.bincount(ids.ravel()[:n], minlength=n) / n
    diff = df.to_numpy()
    means = diff.mean(0)
    err = w @ diff - means
    se = err.std(0, ddof=1)
    assert se.min() > 0
    width = np.quantile(abs(err / se).max(1), 0.975) * se
    tab = pd.DataFrame(dict(delta=means, low=means - width, high=means + width), index=df.columns)
    tab.to_csv(OUT / f"{p}.csv")
    log(
        p,
        len(tab),
        (tab.low > 0).sum(),
        (tab.high < 0).sum(),
        tab.loc[tab.index.str.endswith("_500")].nlargest(3, "delta").to_string(),
    )


if __name__ == "__main__":
    OUT.mkdir()
    (OUT / "script.sha").write_text(s.sha(Path(__file__)))
    for p in s.PERIODS:
        run(p)
