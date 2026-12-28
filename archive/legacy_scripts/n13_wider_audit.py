"""5719 Aggregate diagnostics only. Never export an oracle list."""

from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as s
from n13_minute_phase import log

OUT = s.ROOT / "independent500_5719"


def run(p):
    f = s.file(5518, p)
    assert s.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    days, v, sym = z["days"], z["vol"], z["symbols"]
    r = s.file(5353, p)
    assert s.sha(r) == s.read(r.with_suffix(".json"))[0]
    b = np.load(r)["ranks"].any(1)
    np.testing.assert_equal(z["blocked"], b)
    h = s.ROOT / "independent500_10" / p / "history.npz"
    assert s.sha(h) == s.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0 and not (b & y).any()
    row = np.arange(len(m))[:, None]
    base = np.load(s.ROOT / "retained_top3" / f"tail_{p}.npz")["orders"]
    union = np.zeros_like(y)
    best = np.zeros(len(m))
    for k in (5713, 5715, 5717):
        if k == 5717:
            before = union.copy()
        f = s.file(k, p)
        assert s.sha(f) == f.with_suffix(".sha").read_text()
        a = np.load(f)
        np.testing.assert_equal(a["days"], days)
        np.testing.assert_equal(a["orders"][:, 0], base)
        daily = pd.read_csv(f.parent / f"{p}_daily.csv")
        np.testing.assert_equal(daily.miss.to_numpy(), m)
        for name, x in zip(
            s.read(f.parent / "plan.json")["names"], a["orders"].transpose(1, 0, 2), strict=True
        ):
            assert not b[row, x].any() and (v[row, x] > 0).all()
            assert (np.diff(np.sort(x.astype(int)), axis=1) > 0).all()
            union[row, x] = True
            count = y[row, x].sum(1)
            np.testing.assert_allclose(daily[name + "_500"], count / m, atol=1e-12)
            best = np.maximum(best, count)
    covered = (union & y).sum(1)
    oracle = np.minimum(500, covered)
    assert (best <= oracle).all()
    tab = pd.DataFrame(
        dict(day=days, size=union.sum(1), best=best / m, oracle=oracle / m, coverage=covered / m)
    )
    base_mask = np.zeros_like(y)
    base_mask[row, base] = True
    fresh = union & ~before
    for name, part in [("base", base_mask), ("old_extra", before & ~base_mask), ("new", fresh)]:
        tab[name + "_size"] = part.sum(1)
        tab[name + "_hits"] = (part & y).sum(1)
        tab[name + "_rate"] = tab[name + "_hits"] / m
        log(p, name, "precision", tab[name + "_hits"].sum() / tab[name + "_size"].sum())
    np.testing.assert_equal(tab.base_hits + tab.old_extra_hits + tab.new_hits, covered)
    tab["base_plus_new_limit"] = np.minimum(tab.base_hits + tab.new_hits, 500) / m
    ranks = np.zeros_like(v, dtype=np.int32)
    for i, x in enumerate(v):
        ids = np.flatnonzero(x > 0)
        ranks[i, ids[np.lexsort((sym[ids], -x[ids]))]] = np.arange(1, len(ids) + 1)
    bands = np.searchsorted([0, 500, 1000, 2000], ranks)
    total = np.zeros(len(m))
    for j, name in enumerate(["outside", "first500", "next500", "next1000", "rest"]):
        cnt = ((bands == j) & y & ~union).sum(1)
        total += cnt
        tab[name] = cnt
        tab[name + "_share"] = cnt / m
    np.testing.assert_equal(covered + total, m)
    tab.to_csv(OUT / f"{p}.csv", index=False)
    log(p, tab.mean(numeric_only=True).to_string())


if __name__ == "__main__":
    OUT.mkdir()
    (OUT / "script.sha").write_text(s.sha(Path(__file__)))
    for p in s.PERIODS:
        run(p)
