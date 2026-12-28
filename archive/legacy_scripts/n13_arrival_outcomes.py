import sys
import numpy as np
import pandas as pd
from n13_minute_phase import log
import n13_peer_partition as src
from n13_transition_audit import frozen

OUT = src.ROOT / "independent500_5587"


def check(p, rng):
    src.audit(p)
    z = frozen(5586, p)
    a = np.load(src.file(5353, p))
    np.testing.assert_equal(z["days"], a["days"])
    ranks = a["ranks"]
    assert ranks.shape[1] == 7 and ranks.max() <= 100
    b = ranks.any(1)
    np.testing.assert_equal(b, z["blocked"])
    f = src.file(4310, p)
    assert src.sha(f) == src.read(f.with_suffix(".json"))[0]
    ref = np.load(f)
    np.testing.assert_equal(ref["days"], z["days"])
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert not (b & y).any() and m.min() > 0
    rows = np.arange(len(m))[:, None]
    base = np.zeros_like(b)
    base[rows, ref["orders"][:, src.read(f.parent / "plan.json")["names"].index("steadyTilt")]] = (
        True
    )
    assert not (base & b).any() and (base.sum(1) == 500).all()
    d = np.arange(70, len(m) - 5)
    later = np.logical_or.reduce([b[d + k] for k in range(1, 6)])
    names = src.read(src.file(5586, p).parent / "plan.json")["names"]
    daily = pd.read_csv(src.file(5586, p).parent / f"{p}_daily.csv")
    np.testing.assert_equal(daily.miss.to_numpy(), m)
    for j, ids in enumerate(z["orders"].transpose(1, 0, 2)):
        name = names[j]
        picked = np.zeros_like(b)
        picked[rows, ids] = True
        assert not (picked & b).any() and (picked.sum(1) == 500).all()
        rate = (picked & y).sum(1) / m
        np.testing.assert_allclose(rate, daily[name + "_500"], atol=1e-13, rtol=0)
        if name not in ("arrival", "pure"):
            continue
        info = {}
        for k, mask in [("in", (picked & ~base)[d]), ("out", (base & ~picked)[d])]:
            info[k] = mask.sum(1)
            info[k + "_entry"] = (mask & later).sum(1)
            info[k + "_hit"] = (mask & y[d]).sum(1)
            info[k + "_both"] = (mask & y[d] & later).sum(1)
        df = pd.DataFrame(info, index=z["days"][d])
        np.testing.assert_equal(info["in"], info["out"])
        df["entry_delta"] = df.in_entry - df.out_entry
        df["rate_pp"] = 100 * (df.in_hit - df.out_hit) / m[d]
        df.to_csv(OUT / f"{p}_{name}.csv")
        x = df[["entry_delta", "rate_pp"]].to_numpy()
        reps = []
        for _ in range(50):
            idx = (rng.integers(len(d), size=(100, 61, 1)) + np.arange(20)) % len(d)
            reps.append(x[idx.reshape(100, -1)[:, : len(d)]].mean(1))
        log(
            p,
            name,
            len(df),
            df.mean().round(5).to_dict(),
            np.quantile(np.vstack(reps), [0.025, 0.975], axis=0),
        )


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    rng = np.random.default_rng(5587)
    for p in src.PERIODS:
        check(p, rng)
