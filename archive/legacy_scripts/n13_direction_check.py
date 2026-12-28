"""Independent edge timing and paired daily outcome checks."""

import sys
import n13_directed_links as exp
import n13_peer_partition as src
import numpy as np
import pandas as pd
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5551"


def direct(r, t, i, k):
    values = []
    for j in range(max(t - 131, 1), t - 5):
        pre = r[j - 1 : j + 1, [i, k]].sum(0) / 0.04
        post = r[j + 2 : j + 6, [i, k]].sum(0) / 0.06
        own, peer = np.clip(pre, -1, 1)
        a, b = np.clip(post, -1, 1)
        values.append(peer * a - own * b)
    x = np.array(values)
    if np.isfinite(x).sum() < 60:
        return 0, 0
    left, right = x[: len(x) // 2], x[len(x) // 2 :]
    lft = np.nanmean(left) if np.isfinite(left).any() else 0
    rgt = np.nanmean(right) if np.isfinite(right).any() else 0
    return (np.sign(lft) * min(abs(lft), abs(rgt)) if lft * rgt > 0 else 0), np.nanmean(x)


def edges(p):
    days, sym, r = exp.graph.price(p)
    r -= np.nanmedian(r, axis=1, keepdims=True)
    f = src.file(5548, p)
    assert src.sha(f) == src.read(src.file(5550, p).parent / "plan.json")["graphs"][p]
    g = np.load(f)["links"]
    records = []
    for offset in [0, 20, 100, 400, 900, 1200]:
        t = offset + 60
        links = g[offset // 20]
        w = exp.weights(r[:t], links)
        for kind, nb in enumerate(links):
            valid = np.argwhere(nb >= 0)
            for pos in np.linspace(0, len(valid) - 1, 24, dtype=int):
                i, j = valid[pos]
                k = nb[i, j]
                ref = direct(r, t, i, k)
                actual = w[:, kind, i, j]
                np.testing.assert_allclose(actual, ref, atol=1e-12, rtol=0)
                records.append(
                    [days[offset], kind, sym[i], sym[k], *ref, np.max(abs(actual - ref))]
                )
    df = pd.DataFrame(records, columns="day kind stock neighbor stable mean error".split())
    df.to_csv(OUT / f"{p}_edges.csv", index=False)
    log(p, len(df), df.error.max())


def metrics(p):
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    src.audit(p)
    ranks = np.load(src.file(5353, p))["ranks"]
    assert ranks.shape[1] == 7 and ranks.max() <= 100
    blocked = ranks.any(1)
    assert not (blocked & y).any()
    rows = np.arange(len(y))[:, None]
    ref = src.file(4310, p)
    assert src.sha(ref) == src.read(ref.with_suffix(".json"))[0]
    ctrl = np.load(ref)["orders"][
        :, src.read(ref.parent / "plan.json")["names"].index("steadyTilt")
    ]
    denom = np.where(m > 0, m, np.nan)
    scores = {}
    for batch, main, other in [(5549, "repair", "ordinary"), (5550, "forward", "back")]:
        f = src.file(batch, p)
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        z = np.load(f)
        order = z["orders"]
        names = src.read(f.parent / "plan.json")["names"]
        days = z["days"]
        daily = pd.read_csv(f.parent / f"{p}_daily.csv")
        np.testing.assert_equal(days, daily.day.to_numpy())
        np.testing.assert_equal(m, daily.miss.to_numpy())
        np.testing.assert_equal(days, np.load(src.file(5353, p))["days"])
        assert order.shape == (len(days), len(names), 500)
        assert (
            order.min() >= 0
            and order.max() < y.shape[1]
            and (np.diff(np.sort(order, axis=2), axis=2) > 0).all()
        )
        assert not blocked[rows[:, None], order].any()
        assert (z["vol"][rows[:, None], order] > 0).all()
        base = y[rows, ctrl].sum(1) / denom
        np.testing.assert_allclose(base, daily.control, atol=1e-13, rtol=0)
        for j, name in enumerate(names):
            hits = np.cumsum(y[rows, order[:, j]], axis=1)
            for k in (300, 400, 500):
                np.testing.assert_allclose(
                    hits[:, k - 1] / denom, daily[f"{name}_{k}"], atol=1e-13, rtol=0
                )
        for col in ["control", "risk_500", other + "_500"]:
            scores[f"{p}_{main}_{col}"] = daily[main + "_500"] - daily[col]
    df = pd.DataFrame(scores)
    df.groupby(pd.Series(days).str[:4]).mean().mul(100).to_csv(OUT / f"{p}_annual_pp.csv")
    log(p, len(days), int(m.sum()), int((m == 0).sum()))
    return df


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    x = np.zeros((132, 2))
    x[::11, 1] = 0.04
    x[3::11, 0] = 0.06
    w = exp.weights(x, np.array([[[1], [0]], [[1], [0]]]))
    assert w[0, 0, 0, 0] > 0 and w[0, 0, 1, 0] < 0
    rng = np.random.default_rng(5551)
    means = []
    reps = []
    for p in src.PERIODS:
        edges(p)
        df = metrics(p)
        means.append(df.mean())
        blocks = []
        for _ in range(50):
            idx = (rng.integers(len(df), size=(100, 61, 1)) + np.arange(20)) % len(df)
            blocks.append(np.nanmean(df.to_numpy()[idx.reshape(100, -1)[:, : len(df)]], axis=1))
        reps.append(np.vstack(blocks))
    avg = pd.concat(means)
    err = np.hstack(reps) - avg.to_numpy()
    sd = err.std(0, ddof=1)
    cutoff = np.quantile(np.max(abs(err / sd), axis=1), 0.95)
    table = pd.DataFrame(dict(delta=avg, lo=avg - cutoff * sd, hi=avg + cutoff * sd)) * 100
    table.to_csv(OUT / "intervals_pp.csv")
    log(table)
