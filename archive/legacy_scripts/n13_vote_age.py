import sys
import json
from pathlib import Path
import numpy as np
from n13_minute_phase import log
import n13_peer_partition as src
import n13_path_symmetry as diag

KS = [5590, 5592, 5593, 5595, 5596, 5597, 5599, 5601, 5603, 5605]
OUT = src.ROOT / "independent500_5609"
NAMES = "risk fresh stable change average spread votes".split()


def freeze(p):
    z = np.load(src.file(5590, p))
    v = z["vol"]
    sym = z["symbols"]
    sets = []
    for k in KS:
        f = src.file(k, p)
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        a = np.load(f)
        np.testing.assert_equal(z["days"], a["days"])
        np.testing.assert_equal(sym, a["symbols"])
        sets.append(a["orders"][:, int(k != 5590) :])
    orders = np.empty((len(v), len(NAMES), 500), dtype=int)
    orders[:, 0] = sets[0][:, 0]
    counts = np.zeros_like(v, dtype=np.uint8)
    size = []
    for i, row in enumerate(v):
        if i % 300 == 0:
            log(p, i)
        indices = np.concatenate([a[i] for a in sets])
        assert indices.shape == (69, 500)
        ids, idx = np.unique(indices.ravel(), return_inverse=True)
        size.append(len(ids))
        counts[i, ids] = np.bincount(idx)
        current = counts[i, ids].astype(float)
        past = counts[max(0, i - 5) : i, ids]
        valid = (v[max(0, i - 5) : i, ids] > 0).all(0) & (i >= 5)
        if i < 5:
            past = current[None, :]
        hi = past.max(0)
        lo = past.min(0)
        avg = past.mean(0)
        adjustments = [
            np.maximum(0, current - hi),
            np.minimum(current, lo),
            current - avg,
            avg,
            hi - lo,
            0.0,
        ]
        for j, a in enumerate(adjustments, 1):
            s = current + np.where(valid, a, 0.0)
            orders[i, j] = ids[np.lexsort((sym[ids], -row[ids], -s))[:500]]
        if i in (100, 500, 900):
            check = np.stack(
                [
                    np.bincount(np.concatenate([a[t] for a in sets]).ravel(), minlength=len(sym))
                    for t in range(i - 5, i + 1)
                ]
            )
            np.testing.assert_equal(check, counts[i - 5 : i + 1])
    blocked = np.load(src.file(5353, p))["ranks"].any(1)
    assert not blocked[np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    f = OUT / f"{p}.npz"
    np.savez(
        f,
        orders=orders,
        counts=counts,
        **{k: z[k] for k in ["days", "symbols", "groups", "blocked", "vol"]},
    )
    f.with_suffix(".sha").write_text(src.sha(f))
    log(p, "frozen", np.mean(size))


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary=NAMES[1],
                script=src.sha(Path(__file__)),
                inputs={
                    p: src.audit(p) + [src.sha(src.file(k, p)) for k in KS] for p in src.PERIODS
                },
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
