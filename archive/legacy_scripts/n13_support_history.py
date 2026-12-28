import sys
from pathlib import Path
import json
import numpy as np
from n13_minute_phase import log
import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5622"
NAMES = "risk same pooled inverse free globalvote".split()


def freeze(p):
    f = src.file(5620, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    a = np.load(f)
    v, sym, lists = a["vol"], a["symbols"], a["lists"]
    ref = a["orders"][:, 2]
    panel = np.load(src.ROOT / src.PERIODS[p])
    np.testing.assert_equal(panel["days"], a["days"])
    np.testing.assert_equal(panel["symbols"], sym)
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    tags = np.zeros(v.shape, np.int16)
    for j in range(6):
        tags[np.arange(len(v))[:, None], lists[:, j]] += 1 << j
    hist = np.full(v.shape, np.nan)
    orders = np.empty((len(v), len(NAMES), 500), np.int32)
    orders[:, 0] = a["orders"][:, 0]
    for i in range(len(v)):
        if i % 300 == 0:
            log(p, i)
        t = i - 6
        if t >= 0:
            w = data[61 + t : 61 + i]
            assert len(w) == 6
            valid = np.isfinite(w[:, :, [1, 3, 4, 6]]) & (w[:, :, [1, 3, 4, 6]] > 0)
            ids = np.flatnonzero((tags[t] > 0) & valid.all((0, 2)))
            g = tags[t, ids]
            win = (
                w[-1, ids, 3].astype(float) * w[-1, ids, 6]
                > 1.03 * w[1, ids, 1].astype(float) * w[1, ids, 6]
            ).astype(float)
            count = np.bincount(g)[g]
            other = (np.bincount(g, weights=win)[g] - win) / np.maximum(1, count - 1)
            hist[t, ids] = np.where(count > 1, win - other, np.nan)
        ids = np.flatnonzero(tags[i])
        key = tags[i, ids]
        past = slice(max(0, i - 65), max(0, i - 5))
        values = hist[past][:, ids]
        same = np.where(tags[past][:, ids] == key, values, np.nan)

        def score(x):
            return np.nansum(x, 0) / (5 + np.isfinite(x).sum(0))

        q = score(same)
        r = score(values)
        quota = np.bincount(tags[i, ref[i]], minlength=64)

        def choose(s, fixed):
            o = np.lexsort((sym[ids], -v[i, ids], -s))
            if not fixed:
                return ids[o[:500]]
            k = key[o]
            by = np.argsort(k, kind="stable")
            sizes = np.bincount(k, minlength=64)
            pos = np.arange(len(k)) - (sizes.cumsum() - sizes)[k[by]]
            keep = by[pos < quota[k[by]]]
            out = ids[o[np.sort(keep)]]
            np.testing.assert_equal(np.bincount(tags[i, out], minlength=64), quota)
            return out

        orders[i, 1:] = [
            choose(q, True),
            choose(r, True),
            choose(-q, True),
            choose(q, False),
            choose(r, False),
        ]
        if i in (0, 200, 800):
            np.testing.assert_equal(np.sort(choose(q * 0, True)), np.sort(ref[i]))
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    assert not a["blocked"][np.arange(len(v))[:, None, None], orders].any()
    out = OUT / f"{p}.npz"
    np.savez(
        out, orders=orders, **{k: a[k] for k in ["vol", "blocked", "days", "symbols", "groups"]}
    )
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen")


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary=NAMES[1],
                script=src.sha(Path(__file__)),
                inputs={p: src.audit(p) + [src.sha(src.file(5620, p))] for p in src.PERIODS},
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
