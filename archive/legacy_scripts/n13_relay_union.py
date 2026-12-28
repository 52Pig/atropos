import sys
import json
from pathlib import Path
import numpy as np
from n13_minute_phase import log
import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5568"
B = [4310, 5559, 5560, 5562, 5564, 5565, 5567]
NAMES = ["risk", "vote", "rotate"]


def load(p):
    src.audit(p)
    z = np.load(src.file(5567, p))
    days, sym, v, blocked, groups = [z[k] for k in ["days", "symbols", "vol", "blocked", "groups"]]
    np.testing.assert_equal(blocked, np.load(src.file(5353, p))["ranks"].any(1))
    arrays = []
    allrows = np.zeros_like(blocked, dtype=bool)
    rows = np.arange(len(days))
    for k in B:
        f = src.file(k, p)
        assert src.sha(f) == (
            src.read(f.with_suffix(".json"))[0] if k == 4310 else f.with_suffix(".sha").read_text()
        )
        plan = src.read(f.parent / "plan.json")
        a = np.load(f)
        np.testing.assert_equal(a["days"], days)
        if "symbols" in a:
            np.testing.assert_equal(a["symbols"], sym)
        names = plan["names"]
        j = names.index("steadyTilt" if k == 4310 else plan["primary"])
        ids = a["orders"]
        if k == 4310:
            ids = ids[:, j : j + 1]
            j = 0
        assert ids.min() >= 0 and ids.max() < len(sym)
        assert (np.diff(np.sort(ids, axis=2), axis=2) > 0).all()
        assert not blocked[rows[:, None, None], ids].any()
        allrows[rows[:, None, None], ids] = True
        arrays.append(ids[:, j])
    arr = np.stack(arrays, axis=1)
    votes = np.zeros_like(v, dtype=np.int8)
    best = np.full_like(v, 501, dtype=np.int16)
    for sample in arrays:
        ix = rows[:, None], sample
        votes[ix] += 1
        best[ix] = np.minimum(best[ix], np.arange(500))
    assert (votes.sum(1) == 3500).all()
    vote = []
    rotate = []
    for i in rows:
        ids = np.flatnonzero(votes[i])
        vote.append(ids[np.lexsort((sym[ids], best[i, ids], -votes[i, ids]))[:500]])
        a = arr[i].T.ravel()
        rotate.append(a[np.sort(np.unique(a, return_index=True)[1])[:500]])
    orders = np.stack([z["orders"][:, 0], vote, rotate], axis=1)
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    assert (v[rows[:, None, None], orders] > 0).all()
    target = OUT / f"{p}.npz"
    np.savez(
        target,
        days=days,
        symbols=sym,
        vol=v,
        blocked=blocked,
        groups=groups,
        orders=orders,
        votes=votes,
        allrows=allrows,
    )
    target.with_suffix(".sha").write_text(src.sha(target))
    log(p, "frozen")


def ceiling(p):
    z = np.load(OUT / f"{p}.npz")
    h = np.load(src.ROOT / "independent500_10" / p / "history.npz")
    m = h["miss"]
    y = h["label"] == 1
    np.testing.assert_equal(y.sum(1), m)
    for key, scope in zip(
        ["any", "two", "all"], [z["votes"] > 0, z["votes"] >= 2, z["allrows"]], strict=True
    ):
        hits = (scope & y).sum(1)
        bound = np.minimum(hits, 500) / np.where(m > 0, m, np.nan)
        log(p, key, scope.sum(1).mean(), np.nanmean(bound))
        np.savetxt(
            OUT / f"{p}_{key}.csv",
            np.c_[scope.sum(1), hits, m, bound],
            delimiter=",",
            header="size,hits,miss,bound",
        )


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                batches=B,
                script=src.sha(Path(__file__)),
                inputs={p: [src.sha(src.file(k, p)) for k in B] for p in src.PERIODS},
            )
        )
    )
    for p in src.PERIODS:
        load(p)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
        ceiling(p)
