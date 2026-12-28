import sys
import json
from pathlib import Path
import numpy as np
from n13_minute_phase import log
import n13_peer_partition as src
import n13_path_symmetry as diag

KS = [5590, 5592, 5593, 5595, 5596, 5597, 5599, 5601, 5603, 5605]
OUT = src.ROOT / "independent500_5607"
NAMES = "risk conservative mean upside dispersion votes".split()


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
    size = []
    for i, row in enumerate(v):
        if i % 300 == 0:
            log(p, i)
        indices = np.concatenate([a[i] for a in sets])
        assert indices.shape == (69, 500)
        ids, idx = np.unique(indices.ravel(), return_inverse=True)
        size.append(len(ids))
        weights = np.tile(np.arange(500, 0, -1, dtype=float), 69)
        mean = np.bincount(idx, weights) / 69
        sd = np.sqrt(np.maximum(0, np.bincount(idx, weights**2) / 69 - mean**2))
        for j, s in enumerate([mean - sd, mean, mean + sd, sd, np.bincount(idx)], 1):
            orders[i, j] = ids[np.lexsort((sym[ids], -row[ids], -s))[:500]]
    blocked = np.load(src.file(5353, p))["ranks"].any(1)
    assert not blocked[np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    f = OUT / f"{p}.npz"
    np.savez(f, orders=orders, **{k: z[k] for k in ["days", "symbols", "groups", "blocked", "vol"]})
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
