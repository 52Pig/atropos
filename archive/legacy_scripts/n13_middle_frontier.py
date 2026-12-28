"""Outcome-only integer lower bounds for a fixed prefix and pool."""

import sys
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5557"


def solve(m, keep, n, t, k):
    take = np.minimum(n, k)
    forced = np.maximum(0, take - (n - t))
    cap = np.minimum(t, take)
    assert (forced <= cap).all()
    base = np.sum((keep + forced) / m)
    upper = np.sum((keep + cap) / m)
    goal = 0.30 * len(m)
    if upper < goal:
        return [take.sum(), upper / len(m), np.nan, np.nan]
    need = 0
    if base < goal:
        cum = base + np.cumsum((cap - forced) / m)
        i = np.searchsorted(cum, goal)
        before = base if i == 0 else cum[i - 1]
        extra = int(np.ceil((goal - before) * m[i]))
        assert 1 <= extra <= cap[i] - forced[i]
        used = forced.copy()
        used[:i] = cap[:i]
        used[i] += extra
        total = np.sum((keep + used) / m)
        assert total >= goal - 1e-10 and total - 1 / m[i] < goal
        need = int(used.sum())
    else:
        need = int(forced.sum())
    return [take.sum(), upper / len(m), need, need / take.sum()]


if __name__ == "__main__":
    OUT.mkdir()
    log(sys.argv)
    for p in src.PERIODS:
        f = src.file(5555, p)
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        z = np.load(f)
        days, ctrl, mid = z["days"], z["ctrl"], z["mid"]
        q = src.ROOT / "independent500_10" / p / "history.npz"
        assert src.sha(q) == src.read(q.with_suffix(".json"))["digest"]
        y = np.load(q)["label"] == 1
        m = np.load(q)["miss"]
        np.testing.assert_equal(m, y.sum(1))
        assert (m > 0).all()
        n = mid.sum(1)
        t = (mid & y).sum(1)
        own = y[np.arange(len(m))[:, None], ctrl]
        prefix = np.column_stack([np.zeros(len(m), int), own.cumsum(1)])
        rows = []
        years = np.array([d[:4] for d in days])
        for year in ["all", *np.unique(years)]:
            idx = np.arange(len(m)) if year == "all" else np.flatnonzero(years == year)
            idx = idx[np.argsort(m[idx], kind="stable")]
            for k in range(1, 501):
                keep = prefix[idx, 500 - np.minimum(k, n[idx])]
                rows.append([year, k, len(idx), *solve(m[idx], keep, n[idx], t[idx], k)])
        df = pd.DataFrame(rows, columns="period k days slots upper required rate".split())
        df.to_csv(OUT / f"{p}.csv", index=False)
        allrows = df[df.period == "all"]
        check = pd.read_csv(src.file(5556, p).parent / f"{p}_bound.csv")
        np.testing.assert_allclose(allrows.upper, check.bound.to_numpy()[1:], atol=1e-12, rtol=0)
        byyear = df[df.period != "all"].groupby("k")
        req = byyear.required.sum(min_count=len(np.unique(years))) / byyear.slots.sum()
        req.to_csv(OUT / f"{p}_annual_min.csv")
        log(
            p,
            df[df.k == 100].to_string(index=False),
            allrows.nsmallest(1, "rate").to_string(index=False),
            req.notna().sum(),
        )
