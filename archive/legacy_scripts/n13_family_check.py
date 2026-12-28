from pathlib import Path
import numpy as np
import pandas as pd
import json
import sys
from n13_minute_phase import log
import n13_peer_partition as src
from n13_loss_groups import KS

OUT = src.ROOT / "independent500_5606b"
ALL = KS + [5605]


def check(p, rng):
    src.audit(p)
    f = src.file(4310, p)
    assert src.sha(f) == src.read(f.with_suffix(".json"))[0]
    ref = np.load(f)
    panel = np.load(src.ROOT / src.PERIODS[p])
    symbols = panel["symbols"]
    np.testing.assert_equal(panel["days"], ref["days"])
    features = np.load(src.ROOT / "independent500_10" / p / "features.npz")
    np.testing.assert_equal(symbols, features["sym"])
    base = ref["orders"][:, src.read(f.parent / "plan.json")["names"].index("steadyTilt")]
    blocked = np.load(src.file(5353, p))["ranks"].any(1)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0
    ctrl = np.take_along_axis(y, base, axis=1).sum(1) / m
    cols = []
    records = []
    for k in ALL:
        f = src.file(k, p)
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        z = np.load(f)
        np.testing.assert_equal(z["days"], ref["days"])
        np.testing.assert_equal(z["symbols"], symbols)
        np.testing.assert_equal(z["blocked"], blocked)
        df = pd.read_csv(f.parent / f"{p}_daily.csv", dtype={"day": str})
        np.testing.assert_equal(df.day.to_numpy(), z["days"])
        np.testing.assert_equal(df.miss.to_numpy(), m)
        np.testing.assert_allclose(df.control, ctrl, atol=1e-12, rtol=0)
        cfg = src.read(f.parent / "plan.json")
        orders = z["orders"]
        assert orders.shape == (len(m), len(cfg["names"]), 500)
        assert orders.min() >= 0 and orders.max() < blocked.shape[1]
        assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
        assert not blocked[np.arange(len(m))[:, None, None], orders].any()
        for j, name in enumerate(cfg["names"]):
            hits = np.take_along_axis(y, orders[:, j], axis=1).sum(1)
            rate = hits / m
            np.testing.assert_allclose(rate, df[name + "_500"], atol=1e-12, rtol=0)
            if name == "risk" and k != ALL[0]:
                np.testing.assert_equal(rate - ctrl, cols[0])
                continue
            cols.append(rate - ctrl)
            records.append(
                (k, name, name == cfg["primary"], rate.mean(), hits.mean(), hits.mean() / 500)
            )
        log(p, k, "verified")
    delta = np.stack(cols, axis=1)
    n = len(m)
    err = []
    for _ in range(50):
        starts = rng.integers(n, size=(100, (n + 19) // 20))
        ids = ((starts[:, :, None] + np.arange(20)) % n).reshape(100, -1)[:, :n]
        w = np.stack([np.bincount(i, minlength=n) for i in ids])
        err.extend(np.abs((w - 1) @ delta / n).max(1))
    frame = pd.DataFrame(records, columns="batch name primary recall hits precision".split())
    frame["delta_pp"] = 100 * delta.mean(0)
    return frame, np.array(err)


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                script=src.sha(Path(__file__)),
                diagnostic_only=True,
                seed=5606,
                inputs={p: [src.sha(src.file(k, p)) for k in ALL] for p in src.PERIODS},
            )
        )
    )
    rng = np.random.default_rng(5606)
    results = {p: check(p, rng) for p in src.PERIODS}
    half = np.quantile(np.max([a[1] for a in results.values()], axis=0), 0.95) * 100
    for p, (df, _) in results.items():
        df["low"] = df.delta_pp - half
        df["high"] = df.delta_pp + half
        df.to_csv(OUT / f"{p}.csv", index=False)
        log(
            p,
            len(df),
            half,
            df.nlargest(3, "recall").to_string(index=False),
            df[df.primary].nlargest(1, "recall").to_string(index=False),
        )
