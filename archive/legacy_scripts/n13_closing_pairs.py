"""Coverage, placebo and conditional checks for closing signals."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_closing_test import src, minute, rank, average

OUT = src.ROOT / "independent500_5685"
NAMES = "close lead week leadWeek amount price reversal missing".split()


def freeze(p):
    f = src.file(5671, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    g = z["strata"]
    days = z["days"]
    plan = src.read(minute.OUT / "activation.json")
    ref = src.file(5518, p)
    assert src.sha(ref) == ref.with_suffix(".sha").read_text()
    np.testing.assert_array_equal(z["vol"], np.load(ref)["vol"])
    np.testing.assert_array_equal(g >= 0, z["vol"] > 0)
    bins = np.zeros((len(days), len(NAMES), g.shape[1]), np.int8)
    window = np.full((5, g.shape[1], 2), np.nan, np.float32)
    for i, day in enumerate(days):
        d = day.replace("-", "")
        file = minute.OUT / f"{d}.npz"
        assert src.sha(file) == plan["cache"][d]
        with np.load(file) as a:
            idx = a["idx"]
            assert a["day"].item() == d and (g[i, idx] >= 0).all()
            x = rank(a["out"]).astype(np.float32)
        price, q, r, amount, b, c, _, trend = x.T[:8]
        event = np.maximum(amount - b, 0) * (price - q)
        lead = np.maximum(b - c, 0) * (q - r)
        window[:-1] = window[1:].copy()
        window[-1] = np.nan
        window[-1, idx] = np.stack([event, lead], 1)
        means = average(window[:, idx], 4)
        reversal = np.maximum(amount, 0) * np.maximum(-trend, 0) * price
        vals = rank(np.column_stack([event, lead, means, amount, price, reversal]))
        bins[i, :-1][:, idx] = np.where(vals >= 0.3, 1, np.where(vals <= -0.3, -1, 0)).T
        bins[i, -1, g[i] >= 0] = 1
        bins[i, -1, idx] = -1
        if i % 300 == 0:
            minute.log(p, i)
    target = OUT / f"{p}.npz"
    np.savez_compressed(target, days=days, g=g, bins=bins)
    target.with_suffix(".sha").write_text(src.sha(target))
    minute.log(p, "frozen")


def match(side, g, y):
    ids = side != 0
    keys = g[ids] * 2 + (side[ids] < 0)
    assert (keys >= 0).all()
    a, b = np.bincount(keys, minlength=180).reshape(-1, 2).T
    h, j = np.bincount(keys, weights=y[ids], minlength=180).reshape(-1, 2).T
    w = np.minimum(a, b)
    keep = w >= 2
    n = w[keep].sum()

    def rate(hits, count):
        return np.dot(w[keep], hits[keep] / count[keep]) / n if n else np.nan

    return [a.sum(), b.sum(), n, rate(h, a), rate(j, b)]


def review(p):
    f = OUT / f"{p}.npz"
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    bins, g, days = z["bins"], z["g"], z["days"]
    ref = src.file(4310, p)
    assert src.sha(ref) == src.read(ref.with_suffix(".json"))[0]
    base = np.load(ref)["orders"][
        :, src.read(ref.parent / "plan.json")["names"].index("steadyTilt")
    ]
    hist = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(hist) == src.read(hist.with_suffix(".json"))["digest"]
    y = np.load(hist)["label"] == 1
    m = np.load(hist)["miss"]
    np.testing.assert_array_equal(m, y.sum(1))
    assert m.min() > 0
    inside = np.zeros_like(y)
    inside[np.arange(len(days))[:, None], base] = True
    outside = bins[:, -1] == 1
    count = (outside & y & ~inside).sum(1)
    actual = (inside & y).sum(1)
    cov = pd.DataFrame(
        dict(
            day=days,
            missing=outside.sum(1),
            miss=m,
            missing_targets=(outside & y).sum(1),
            additional=count,
            base=actual / m,
            upper=np.minimum(500, actual + count) / m,
        )
    )
    cov.to_csv(OUT / f"{p}_coverage.csv", index=False)
    minute.log(p, cov.mean(numeric_only=True).to_dict())
    rows = []
    for i, day in enumerate(days):
        for j, name in enumerate(NAMES):
            rows.append([day, name, *match(bins[i, j], g[i], y[i])])
    df = pd.DataFrame(rows, columns="day name upper lower paired high low".split())
    df["delta"] = df.high - df.low
    df.to_csv(OUT / f"{p}_daily.csv", index=False)

    table = df.groupby("name").mean(numeric_only=True)
    mat = df.pivot(index="day", columns="name", values="delta")
    table["valid"] = mat.count()
    mat = mat.loc[:, mat.count() >= 100]
    n = len(mat)
    rng = np.random.default_rng(5685)
    weights = np.empty((4000, n))
    for j in range(len(weights)):
        ids = (rng.integers(n, size=((n + 19) // 20, 1)) + np.arange(20)) % n
        weights[j] = np.bincount(ids.flatten()[:n], minlength=n)
    denominator = weights @ mat.notna().to_numpy(float)
    draws = (weights @ mat.fillna(0).to_numpy()) / np.maximum(1, denominator)
    err = draws[(denominator > 0).all(1)] - mat.mean().to_numpy()
    assert len(err) >= 3900
    se = err.std(0, ddof=1)
    assert (se > 0).all()
    band = np.quantile(np.abs(err / se).max(1), 0.975) * se
    table.loc[mat.columns, "lo"] = mat.mean() - band
    table.loc[mat.columns, "hi"] = mat.mean() + band
    table.to_csv(OUT / f"{p}_summary.csv")
    minute.log(p, table.to_string())


if __name__ == "__main__":
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                script=src.sha(Path(__file__)),
                inputs=[
                    src.sha(minute.OUT / "activation.json"),
                    *[src.sha(src.file(5671, p)) for p in src.PERIODS],
                ],
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        target = src.file(5684, p)
        assert src.sha(target) == target.with_suffix(".sha").read_text()
    for p in src.PERIODS:
        review(p)
