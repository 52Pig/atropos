import sys
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5577"


def frozen(k, p):
    f = src.file(k, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    return np.load(f)


def audit(p):
    src.audit(p)
    old = frozen(5568, p)
    days = old["days"]
    ranks = np.load(src.file(5353, p))
    np.testing.assert_equal(days, ranks["days"])
    rank = ranks["ranks"]
    assert rank.shape[1] == 7 and rank.max() <= 100
    blocked = rank.any(1)
    inside = old["votes"] > 0
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    assert not (y & blocked).any()
    den = np.where(m > 0, m, np.nan)
    base = (inside & y).sum(1)
    both = inside.copy()
    row = np.arange(len(days))[:, None]
    records = []
    for k in [5574, 5576]:
        z = frozen(k, p)
        f = src.file(k, p)
        plan = src.read(f.parent / "plan.json")
        assert plan["inputs"][p] == src.audit(p) + [src.sha(src.file(5568, p))]
        for key in ["days", "symbols", "vol", "blocked"]:
            np.testing.assert_equal(z[key], old[key])
        df = pd.read_csv(f.parent / f"{p}_daily.csv")
        np.testing.assert_equal(df.miss.to_numpy(), m)
        np.testing.assert_equal(df.day.to_numpy(), days)
        orders = z["orders"]
        assert orders.shape == (len(days), len(plan["names"]), 500)
        assert orders.min() >= 0 and orders.max() < y.shape[1]
        assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
        vol = z["vol"]
        for j, n in enumerate(plan["names"]):
            ids = orders[:, j]
            assert not blocked[row, ids].any() and (vol[row, ids] > 0).all()
            hits = y[row, ids]
            for size in [300, 400, 500]:
                np.testing.assert_allclose(
                    hits[:, :size].sum(1) / den, df[f"{n}_{size}"], atol=1e-13, rtol=0
                )
            if n == plan["primary"]:
                both[row, ids] = True
            ext = ~inside[row, ids]
            added = (hits & ext).sum(1)
            records.append(
                [
                    k,
                    n,
                    ext.sum(1).mean(),
                    added.mean(),
                    np.nanmean(added / den),
                    np.nanmean(np.minimum(500, base + added) / den),
                ]
            )
    table = pd.DataFrame(records, columns="batch name outsiders hits share ceiling".split())
    table.to_csv(OUT / f"{p}.csv", index=False)
    log(
        p,
        len(m),
        m.sum(),
        (m == 0).sum(),
        table.iloc[[1, 7]].to_string(),
        np.nanmean(np.minimum((both & y).sum(1), 500) / den),
    )


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    for p in src.PERIODS:
        audit(p)
