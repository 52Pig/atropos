import sys
from itertools import permutations
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_share_migration import inputs
import n13_peer_partition as src

OUT = src.ROOT / "independent500_5634"


def read(p):
    src.audit(p)
    z, x, _, _, base = inputs(p)
    valid = x[:, 0] > 0
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    m = np.load(h)["miss"]
    y = np.load(h)["label"] == 1
    np.testing.assert_equal(m, y.sum(1))
    assert (np.diff(np.sort(base, axis=1), axis=1) > 0).all()
    assert not np.take_along_axis(z["blocked"], base, 1).any()
    n = valid.sum(1)
    pos = (valid & y).sum(1)
    assert min(pos) > 0 and min(m) > 0
    hit = np.take_along_axis(y, base, 1).cumsum(1)
    ids = np.arange(len(n))
    for k, size in [("500", np.full_like(n, 500)), ("pct08", n * 8 // 100)]:
        assert size.min() > 0 and size.max() <= 500
        hits = hit[ids, size - 1]
        df = pd.DataFrame(
            dict(
                day=z["days"],
                n=n,
                k=size,
                coverage=pos / m,
                selection=size / n,
                lift=hits / size * n / pos,
                rate=hits / m,
                precision=hits / size,
                random=size / n * pos / m,
            )
        )
        np.testing.assert_allclose(df.coverage * df.selection * df.lift, df.rate)
        df.to_csv(OUT / f"{p}_{k}.csv", index=False)
        df.groupby(pd.to_datetime(df.day).dt.year).mean(numeric_only=True).to_csv(
            OUT / f"{p}_{k}_years.csv"
        )
        log(p, k, df.mean(numeric_only=True).to_dict())
        if k == "500":
            f = df[["coverage", "selection", "lift"]].to_numpy()
    return np.stack(
        [np.prod(f[:, [j for j in range(3) if mask >> j & 1]], axis=1) for mask in range(8)], axis=1
    )


def sample(x, rng):
    n = len(x)
    draws = [x.mean(0, keepdims=True)]
    for _ in range(40):
        idx = (rng.integers(n, size=(100, (n + 19) // 20, 1)) + np.arange(20)) % n
        draws.append(x[idx.reshape(100, -1)[:, :n]].mean(1))
    return np.vstack(draws)


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    rng = np.random.default_rng(5634)
    e = sample(read("early"), rng)
    r = sample(read("recent"), rng)
    val = r * e[:, ::-1]
    out = np.zeros((len(e), 3))
    for perm in permutations(range(3)):
        mask = 0
        for j in perm:
            nxt = mask | (1 << j)
            out[:, j] += (val[:, nxt] - val[:, mask]) / 6
            mask = nxt
    np.testing.assert_allclose(out.sum(1), r[:, -1] - e[:, -1])
    df = pd.DataFrame(
        np.vstack([out[0], np.quantile(out[1:], [0.025, 0.975], axis=0)]).T * 100,
        columns=["pp", "lower", "upper"],
        index=["coverage", "selection", "lift"],
    )
    df.to_csv(OUT / "decomposition.csv")
    log(df.to_string())
