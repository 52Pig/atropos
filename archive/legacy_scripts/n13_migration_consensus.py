import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_within_arrival import inputs
import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5596"
NAMES = "risk votes reciprocal rare family new balanced".split()
BATCH = [5590, 5592, 5593, 5595]


def audit(p):
    h = src.audit(p)
    for k in BATCH:
        f = src.file(k, p)
        digest = src.sha(f)
        assert digest == f.with_suffix(".sha").read_text()
        h.extend([digest, src.sha(f.parent / "plan.json")])
    return h


def freeze(p):
    z, x, h, g, base = inputs(p)
    sym = z["symbols"]
    sets = []
    for k in BATCH:
        f = src.file(k, p)
        a = np.load(f)
        cfg = src.read(f.parent / "plan.json")
        np.testing.assert_equal(a["symbols"], sym)
        np.testing.assert_equal(a["days"], z["days"])
        sets.append(a["orders"][:, cfg["names"].index(cfg["primary"])])
    sets.append(base)
    votes = np.zeros_like(g, dtype=np.int8)
    orders = np.empty((len(g), len(NAMES), 500), dtype=np.int32)
    orders[:, 0] = z["orders"][:, 0]
    for i, row in enumerate(g):
        if i % 300 == 0:
            log(p, i)
        ranks = np.zeros((5, len(sym)), dtype=int)
        ranks[np.arange(5)[:, None], np.stack([a[i] for a in sets])] = np.arange(1, 501)
        mask = ranks > 0
        votes[i] = mask.sum(0)
        assert votes[i].sum() == 2500
        ids = np.flatnonzero(votes[i])
        v = x[i, 0, ids]

        def order(score, ids=ids, v=v):
            return ids[np.lexsort((sym[ids], -v, -score[ids]))]

        a = order(votes[i])
        rr = (mask / (100 + ranks)).sum(0)
        active = np.bincount(row[base[i]], minlength=270) > 0
        flag = active[row[a]]
        pair = np.r_[a[flag][:250], a[~flag][:250]]
        balanced = np.r_[pair, a[~np.isin(a, pair)]][:500]
        picked = order(mask[:4].sum(0))
        assert (mask[:4, picked[:500]].any(0)).all()
        orders[i, 1:] = np.stack(
            [
                a[:500],
                order(rr)[:500],
                order(-votes[i])[:500],
                order(votes[i] + mask[4])[:500],
                picked[:500],
                balanced,
            ]
        )
    assert not z["blocked"][np.arange(len(g))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    out = OUT / f"{p}.npz"
    np.savez(
        out,
        orders=orders,
        votes=votes,
        **{k: z[k] for k in ["vol", "blocked", "days", "symbols", "groups"]},
    )
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen")


def describe(p):
    votes = np.load(OUT / f"{p}.npz")["votes"]
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0
    rows = []
    for k in range(1, 6):
        n = (votes == k).sum(1)
        hits = ((votes == k) & y).sum(1)
        rows.append([k, n.mean(), hits.mean(), hits.sum() / n.sum(), (hits / m).mean()])
    df = pd.DataFrame(rows, columns="votes count hits precision share".split())
    df.to_csv(OUT / f"{p}_votes.csv", index=False)
    log(p, df, "union upper", (np.minimum(500, ((votes > 0) & y).sum(1)) / m).mean())


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary="votes",
                script=src.sha(Path(__file__)),
                inputs={p: audit(p) for p in src.PERIODS},
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
        describe(p)
