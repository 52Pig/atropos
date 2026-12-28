import numpy as np
import pandas as pd
from pathlib import Path
import n13_within_limit as parent
from n13_within_limit import src, ceiling, log

OUT = src.ROOT / "independent500_5676"


def check(p):
    old = parent.OUT
    assert src.sha(old / "frozen.py") == (old / "script.sha").read_text()
    f = old / f"{p}.npz"
    assert src.sha(f) == src.read(f.with_suffix(".json"))[0]
    a = np.load(f)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_array_equal(y.sum(1), m)
    ids = a["risk"] >= 0
    nday = len(m)
    rng = np.random.default_rng(5676)
    prev = pd.read_csv(old / f"{p}_daily.csv")
    daily = pd.DataFrame(dict(day=a["days"]))
    for key, size in [("states", 5), ("votes", 4)]:
        g = a[key]
        np.testing.assert_array_equal(g[ids] // size, a["risk"][ids])
        idx = (g + np.arange(nday)[:, None] * 10 * size)[ids]

        def tab(q):
            return np.bincount(q, minlength=nday * 10 * size).reshape(nday, 10 * size)

        counts = tab(idx)
        hits = tab(idx[y[ids]])
        actual = ceiling(counts, hits, 1) / m
        np.testing.assert_allclose(actual, prev[key + "_1"])
        avail = counts.reshape(nday, 10, size)
        simulated = []
        for j in range(128):
            left = avail.sum(2)
            good = hits.reshape(nday, 10, size).sum(2)
            trials = np.zeros_like(avail)
            for k in range(size - 1):
                take = avail[:, :, k]
                ok = take > 0
                trials[:, :, k][ok] = rng.hypergeometric(good[ok], (left - good)[ok], take[ok])
                good -= trials[:, :, k]
                left -= take
            trials[:, :, -1] = good
            assert ((trials >= 0) & (trials <= avail)).all()
            simulated.append(ceiling(counts, trials.reshape(counts.shape), 1) / m)
        control = np.mean(simulated, 0)
        diff = actual - control
        daily[key] = diff
        draws = rng.integers(nday, size=(4000, (nday + 19) // 20, 1))
        days = ((draws + np.arange(20)) % nday).reshape(4000, -1)[:, :nday]
        ci = np.quantile(diff[days].mean(1), [0.00625, 0.99375])
        log(
            p,
            key,
            actual.mean(),
            control.mean(),
            diff.mean(),
            ci,
            np.std(np.mean(simulated, 1)) / np.sqrt(128),
        )
    daily.to_csv(OUT / f"{p}.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir()
    (OUT / "script.sha").write_text(src.sha(Path(__file__)) + " " + src.sha(Path(parent.__file__)))
    for p in src.PERIODS:
        check(p)
