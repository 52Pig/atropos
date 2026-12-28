import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from n13_minute_phase import log
import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_rebound_level import inputs

KS = [5614, 5615, "5617b", 5618, 5619]
NAMES = "risk reciprocal support unique".split()
OUT = src.ROOT / "independent500_5620"


def freeze(p):
    z, x, h, g, b = inputs(p)
    sym = z["symbols"]
    v = z["vol"]
    parts = [b]
    for k in KS:
        f = src.file(k, p)
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        a = np.load(f)
        for key in ("vol", "days", "symbols", "blocked"):
            np.testing.assert_equal(a[key], z[key])
        parts.append(a["orders"][:, 1])
    lists = np.stack(parts, axis=1)
    orders = np.empty((len(v), 4, 500), np.int32)
    orders[:, 0] = z["orders"][:, 0]
    assert (np.take_along_axis(v, lists.reshape(len(v), -1), axis=1) > 0).all()
    for i, rows in enumerate(lists):
        if i % 300 == 0:
            log(p, i)
        ranks = np.zeros((6, len(sym)), np.int16)
        ranks[np.arange(6)[:, None], rows] = np.arange(1, 501)
        n = (ranks > 0).sum(0)

        def top(score, mask):
            ids = np.flatnonzero(mask)
            return ids[np.lexsort((sym[ids], -v[i, ids], -score[ids]))]

        orders[i, 1] = top(((ranks > 0) / (100.0 + ranks)).sum(0), n > 0)[:500]
        orders[i, 2] = top(n, n > 0)[:500]
        add = top(-ranks.max(0), (n == 1) & (ranks[0] == 0))[:150]
        orders[i, 3] = np.r_[b[i, : 500 - len(add)], add]
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    assert not z["blocked"][np.arange(len(v))[:, None, None], orders].any()
    out = OUT / f"{p}.npz"
    np.savez(
        out,
        orders=orders,
        lists=lists,
        **{k: z[k] for k in ["vol", "blocked", "days", "symbols", "groups"]},
    )
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen")


def check(p):
    f = OUT / f"{p}.npz"
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    a = np.load(f)["lists"]
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    assert m.min() > 0
    n = np.zeros(y.shape, np.int8)
    row = np.arange(len(m))[:, None]
    for group in a.transpose(1, 0, 2):
        n[row, group] += 1
    out = []
    for k, group in zip([4310, *KS], a.transpose(1, 0, 2), strict=True):
        mask = n[row, group] == 1
        hits = (mask & y[row, group]).sum(1)
        out.append(
            (k, mask.sum(1).mean(), hits.mean(), hits.sum() / max(mask.sum(), 1), np.mean(hits / m))
        )
    for k, mask in [("union", n > 0), ("unanimous", n == 6)]:
        hits = (mask & y).sum(1)
        out.append(
            (k, mask.sum(1).mean(), hits.mean(), hits.sum() / max(mask.sum(), 1), np.mean(hits / m))
        )
    df = pd.DataFrame(out, columns="name size hits precision share".split())
    df.to_csv(OUT / f"{p}_unique.csv", index=False)
    log(p, df.to_string(index=False))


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
                    p: src.audit(p) + [src.sha(src.file(k, p)) for k in [4310, *KS]]
                    for p in src.PERIODS
                },
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
        check(p)
