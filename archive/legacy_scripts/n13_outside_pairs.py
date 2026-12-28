import numpy as np
import pandas as pd
import sys
import json
from pathlib import Path
import n13_peer_partition as src
from n13_minute_phase import log
from n13_outside_swap import within

OUT = src.ROOT / "independent500_5571"
NAMES = ["full", "risk", "activity", "fine"]


def pairs(g, x, s):
    idx = np.lexsort((s, x, g))
    groups = g[idx]
    a = np.arange(len(idx))
    left = within(groups)
    right = within(groups[::-1])[::-1]
    other = idx[a - left + right]
    delta = x[other] - x[idx]
    keep = np.flatnonzero(delta >= 0.4)
    take = keep[np.lexsort((s[other[keep]], -delta[keep]))[:150]]
    return np.stack([other[take], idx[take]])


def freeze(p):
    src.audit(p)
    f = src.file(5568, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    sym = z["symbols"]
    rows = np.load(src.file(2124, p))["stats"]
    eligible = (z["votes"] == 0) & (rows[:, 0] > 0)
    assert not (eligible & z["blocked"]).any()
    orders = np.full((len(rows), 4, 2, 150), -1, np.int16)
    for i, row in enumerate(rows):
        if i % 400 == 0:
            log(p, i)
        ids = np.flatnonzero(eligible[i])
        v, price, amt, pos = row[[0, 1, 2, 6]][:, ids]
        b = np.ceil(20 * v)
        a = b * 5 + np.ceil(5 * amt)
        for j, g in enumerate(
            [
                a * 5 + np.ceil(5 * price),
                b,
                a,
                np.ceil(40 * v) * 25 + np.ceil(5 * amt) * 5 + np.ceil(5 * price),
            ]
        ):
            ix = pairs(g, pos, sym[ids])
            assert np.unique(ix).size == ix.size and np.array_equal(g[ix[0]], g[ix[1]])
            orders[i, j, :, : ix.shape[1]] = ids[ix]
    target = OUT / f"{p}.npz"
    np.savez(target, days=z["days"], orders=orders)
    target.with_suffix(".sha").write_text(src.sha(target))
    log(p, "frozen")


def evaluate(p):
    f = OUT / f"{p}.npz"
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    o = z["orders"]
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0
    rows = np.arange(len(m))
    f = src.file(5570, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    old = np.load(f)["orders"]
    df = pd.read_csv(f.parent / f"{p}_daily.csv")
    np.testing.assert_equal(df.day.to_numpy(), z["days"])
    for j, n in enumerate(src.read(f.parent / "plan.json")["names"]):
        np.testing.assert_allclose(y[rows[:, None], old[:, j]].sum(1) / m, df[n + "_500"])
    hits = (y[rows[:, None, None, None], o] & (o >= 0)).sum(-1)
    counts = (o[:, :, 0] >= 0).sum(-1)
    diff = pd.DataFrame(
        (hits[:, :, 0] - hits[:, :, 1]) / m[:, None], columns=[p + "_" + n for n in NAMES]
    )
    diff.groupby(pd.Series(z["days"]).str[:4]).mean().to_csv(OUT / f"{p}_year.csv")
    return diff, pd.DataFrame(
        dict(
            pairs=counts.mean(0),
            coverage=(counts > 0).mean(0),
            high=hits[:, :, 0].mean(0),
            low=hits[:, :, 1].mean(0),
        ),
        index=diff.columns,
    )


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                script=src.sha(Path(__file__)),
                inputs={
                    p: [src.sha(src.file(k, p)) for k in [5568, 2124, 5570]] for p in src.PERIODS
                },
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    rng = np.random.default_rng(5571)
    means = []
    reps = []
    counts = []
    for p in src.PERIODS:
        df, c = evaluate(p)
        counts.append(c)
        means.append(df.mean())
        blocks = []
        for _ in range(50):
            idx = (rng.integers(len(df), size=(100, 61, 1)) + np.arange(20)) % len(df)
            blocks.append(df.to_numpy()[idx.reshape(100, -1)[:, : len(df)]].mean(1))
        reps.append(np.vstack(blocks))
    avg = pd.concat(means)
    err = np.hstack(reps) - avg.to_numpy()
    sd = err.std(0, ddof=1)
    cutoff = np.quantile(np.max(abs(err / sd), axis=1), 0.95)
    t = pd.concat(counts).join(
        pd.DataFrame(dict(delta=avg, lo=avg - cutoff * sd, hi=avg + cutoff * sd)) * 100
    )
    t.to_csv(OUT / "results.csv")
    log(t)
