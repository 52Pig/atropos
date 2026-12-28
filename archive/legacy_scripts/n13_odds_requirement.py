import sys
import numpy as np
import pandas as pd
import n13_peer_partition as s
from n13_minute_phase import log

OUT = s.ROOT / "independent500_5643"


def solve(n, a, m, k, target):
    lo = np.zeros_like(target, dtype=float)
    hi = lo + 1e4

    def rate(t):
        b = n + (t - 1) * (a + k)
        h = 2 * t * a * k / (b + np.sqrt(b * b - 4 * (t - 1) * t * a * k))
        return (h / m).mean(-1, keepdims=True)

    for _ in range(48):
        mid = (lo + hi) / 2
        below = rate(mid) < target
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    np.testing.assert_allclose(rate(hi), target, atol=1e-8)
    return hi


def run(p):
    f = s.file(5642, p)
    assert s.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    ok = z["vol"] > 0
    assert not (ok & z["blocked"]).any()
    h = s.ROOT / "independent500_10" / p / "history.npz"
    assert s.sha(h) == s.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    assert m.min() > 0
    n = ok.sum(1)
    a = (y & ok).sum(1)
    f = s.file(4310, p)
    assert s.sha(f) == s.read(f.with_suffix(".json"))[0]
    o = np.load(f)
    np.testing.assert_equal(z["days"], o["days"])
    base = o["orders"][:, s.read(f.parent / "plan.json")["names"].index("steadyTilt")]
    assert np.take_along_axis(ok, base, 1).all()
    years = np.array([d[:4] for d in z["days"]])
    rows = []
    for k in [300, 400, 500]:
        q = np.take_along_axis(y, base[:, :k], 1).sum(1) / m
        np.testing.assert_allclose(solve(n, a, m, k, np.array([(a * k / n / m).mean()])), 1)
        for yr in ["all", *np.unique(years)]:
            ix = (years == yr) | (yr == "all")
            actual = q[ix].mean()
            r, t = solve(n[ix], a[ix], m[ix], k, np.array([[actual], [0.30]])).ravel()
            rows.append([yr, k, ix.sum(), actual, r, t, t / r])
    df = pd.DataFrame(rows, columns="year k days rate equivalent required ratio".split())
    df.to_csv(OUT / f"{p}.csv", index=False)
    log(p, df[df.k == 500].to_string())
    rng = np.random.default_rng(5643)
    ratios = []
    for i in range(20):
        ix = ((rng.integers(len(m), size=(50, 61, 1)) + np.arange(20)) % len(m)).reshape(50, -1)[
            :, : len(m)
        ]
        target = np.stack([q[ix].mean(1), np.full(50, 0.3)], 0)[:, :, None]
        r, t = solve(n[ix], a[ix], m[ix], 500, target)
        ratios.extend((t / r).ravel())
    ci = np.quantile(ratios, [0.025, 0.975])
    np.savetxt(OUT / f"{p}_ratio_ci.txt", ci)
    log(p, ci)


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    for p in s.PERIODS:
        run(p)
