import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5569"
NAMES = "risk price amount return beta gap position resistance intraday quiet".split()


def freeze(p):
    src.audit(p)
    f = src.file(5568, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    a = np.load(f)
    z = np.load(src.file(2124, p))
    np.testing.assert_equal(a["days"], z["days"])
    v = z["stats"]
    np.testing.assert_equal(v[:, 0], a["vol"])
    eligible = (v[:, 0] > 0) & (a["votes"] == 0)
    assert not (eligible & a["blocked"]).any()
    symbols = a["symbols"]
    bins = np.full(eligible.shape, -1, np.int8)
    orders = []
    for i, row in enumerate(v):
        ids = np.flatnonzero(eligible[i])
        assert len(ids) >= 300
        x = row[:, ids]
        assert np.isfinite(x).all() and x.min() > 0 and x.max() <= 1
        bins[i, ids] = (np.ceil(x[0] * 5) - 1) * 5 + np.ceil(x[2] * 5) - 1
        ss = np.vstack([x, x[6] - x[4], x[6] - x[5], x[6] + x[3] - x[2]])
        order = np.lexsort((np.broadcast_to(symbols[ids], ss.shape), ss), axis=1)
        orders.append(ids[np.stack([order[:, -150:], order[:, :150]], axis=1)])
    t = OUT / f"{p}.npz"
    np.savez(t, bins=bins, orders=np.asarray(orders, dtype=np.int16), days=a["days"])
    t.with_suffix(".sha").write_text(src.sha(t))
    log(p, "frozen", eligible.sum(1).mean())


def evaluate(p):
    f = OUT / f"{p}.npz"
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0
    hits = []
    adj = []
    for i, (b, o) in enumerate(zip(z["bins"], z["orders"], strict=True)):
        ok = b >= 0
        assert (b[o] >= 0).all()
        r = np.bincount(b[ok], weights=y[i, ok], minlength=25) / np.maximum(
            1, np.bincount(b[ok], minlength=25)
        )
        hits.append(y[i, o].sum(-1))
        adj.append((hits[-1] - r[b[o]].sum(-1)) / m[i])
    high, low = np.mean(hits, axis=0).T
    daily = pd.DataFrame(
        np.array(adj)[:, :, 0] - np.array(adj)[:, :, 1], columns=[p + "_" + n for n in NAMES]
    )
    daily.groupby(pd.Series(z["days"]).str[:4]).mean().to_csv(OUT / f"{p}_year.csv")
    return daily, pd.DataFrame(dict(high=high, low=low), index=daily.columns)


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                script=src.sha(Path(__file__)),
                inputs={p: [src.sha(src.file(k, p)) for k in [5568, 2124]] for p in src.PERIODS},
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    rng = np.random.default_rng(5569)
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
