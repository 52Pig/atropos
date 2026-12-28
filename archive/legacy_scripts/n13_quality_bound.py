import sys
import numpy as np
import pandas as pd
from n13_minute_phase import log
import n13_peer_partition as src

out = src.ROOT / "independent500_5563"


def check(p):
    src.audit(p)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    f = src.file(4310, p)
    assert src.sha(f) == src.read(f.with_suffix(".json"))[0]
    z = np.load(f)
    ids = z["orders"][:, src.read(f.parent / "plan.json")["names"].index("steadyTilt")]
    assert not np.load(src.file(5353, p))["ranks"].any(1)[np.arange(len(m))[:, None], ids].any()
    hits = np.c_[np.zeros(len(m)), np.cumsum(y[np.arange(len(m))[:, None], ids], axis=1)]
    base = hits[:, -1]
    den = np.where(m > 0, m, np.nan)

    def rate(k, q):
        return np.nanmean((hits[:, 500 - k] + np.minimum(k * q, m - base)) / den)

    a = []
    for k in [25, 50, 75, 100, 150, 200, 250, 300, 400, 500]:
        lo, hi = 0.0, 1.0
        for _ in range(45):
            mid = (lo + hi) / 2
            if rate(k, mid) >= 0.30:
                hi = mid
            else:
                lo = mid
        a.append(
            (k, rate(k, 1), hi if rate(k, 1) >= 0.3 else np.nan, (base - hits[:, 500 - k]).mean())
        )
    t = pd.DataFrame(a, columns=["k", "ceiling", "required_cap", "lost"])
    log(p, t, next((k for k in range(501) if rate(k, 1) >= 0.3), None))
    t.to_csv(out / f"{p}_bounds.csv", index=False)
    daily = pd.read_csv(src.file(5562, p).parent / f"{p}_daily.csv")
    np.testing.assert_equal(daily.day.to_numpy(), z["days"])
    np.testing.assert_allclose(daily.control, base / den)
    df = pd.DataFrame(
        dict(
            m=m,
            hits=base,
            rate=base / den,
            gap=np.maximum(0, np.ceil(3 * m / 10) - base),
            delta=daily.both_500 - base / den,
        )
    )
    g = df.groupby(pd.qcut(m, 4), observed=True).mean()
    log(p, g)
    g.to_csv(out / f"{p}_strata.csv")


if __name__ == "__main__":
    log(sys.argv)
    out.mkdir()
    for p in src.PERIODS:
        check(p)
