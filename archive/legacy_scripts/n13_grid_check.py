import sys
import json
import numpy as np
import pandas as pd
from n13_compression_need import solve
from n13_minute_phase import log
import n13_peer_partition as src

OUT = src.ROOT / "independent500_5627"


def measure(p, rng):
    hashes = src.audit(p)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"].astype(float)
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0
    baseline = src.file(4310, p)
    assert src.sha(baseline) == src.read(baseline.with_suffix(".json"))[0]
    ref = np.load(baseline)
    base = ref["orders"][:, src.read(baseline.parent / "plan.json")["names"].index("steadyTilt")]
    hits = np.take_along_axis(y, base, 1).sum(1)
    results = {}
    for k in [5625, 5626]:
        f = src.file(k, p)
        plan = src.read(f.parent / "plan.json")
        assert plan["inputs"][p][: len(hashes)] == hashes
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        z = np.load(f)
        days = z["days"]
        np.testing.assert_equal(days, ref["days"])
        valid = z["vol"] > 0
        assert np.take_along_axis(valid, base, 1).all()
        if k == 5625:
            mask = valid
        else:
            np.testing.assert_equal(valid, mask)
        daily = pd.read_csv(f.parent / f"{p}_daily.csv")
        np.testing.assert_equal(days, daily.day.to_numpy())
        np.testing.assert_equal(m, daily.miss.to_numpy())
        values = {}
        for n, a in zip(plan["names"], z["orders"].transpose(1, 0, 2), strict=True):
            values[n] = np.take_along_axis(y, a, 1).sum(1) / m
            np.testing.assert_allclose(values[n], daily[n + "_500"], atol=1e-12)
        pairs = (
            [("migration", "inverse"), ("migration", "strong"), ("migration", "risk")]
            if k == 5625
            else [("grid", "inverse"), ("raw", "placebo"), ("grid", "risk")]
        )
        for a, b in pairs:
            results[f"{a}-{b}"] = 100 * (values[a] - values[b])
    pos = (y & mask).sum(1)
    neg = mask.sum(1) - pos
    assert min(pos) > 0 and min(neg) > 0
    best = solve(m, np.maximum(0, 500 - neg), np.minimum(500, pos), 1 / pos + 1 / neg, False)

    def j(x):
        return np.mean(x / pos - (500 - x) / neg)

    info = dict(
        size=float(mask.sum(1).mean()),
        coverage=float(np.mean(pos / m)),
        reference=float(j(hits)),
        required=float(j(best)),
    )
    (OUT / f"{p}.json").write_text(json.dumps(info))
    log(p, info)
    df = pd.DataFrame(results)
    x = df.to_numpy()
    trim = np.take_along_axis(x, np.argsort(abs(x), axis=0)[: int(0.99 * len(x))], axis=0).mean(0)
    year = df.groupby(pd.to_datetime(days).year).mean()
    year.to_csv(OUT / f"{p}_annual.csv")
    rows = pd.DataFrame(
        dict(
            period=p,
            pair=df.columns,
            mean=x.mean(0),
            trim=trim,
            positive_years=(year > 0).sum().to_numpy(),
        )
    )
    n = len(m)
    blocks = []
    for _ in range(50):
        ids = (rng.integers(n, size=(200, (n + 19) // 20, 1)) + np.arange(20)) % n
        blocks.append(x[ids.reshape(200, -1)[:, :n]].mean(1) - x.mean(0))
    return rows, np.vstack(blocks)


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    rng = np.random.default_rng(5627)
    rows, draws = zip(*(measure(p, rng) for p in src.PERIODS))
    df = pd.concat(rows, ignore_index=True)
    d = np.column_stack(draws)
    se = d.std(0, ddof=1)
    assert se.min() > 0
    q = np.quantile(np.max(abs(d / se), 1), 0.95)
    df["lower"] = df["mean"] - q * se
    df["upper"] = df["mean"] + q * se
    df.to_csv(OUT / "summary.csv", index=False)
    log(df.to_string(index=False))
