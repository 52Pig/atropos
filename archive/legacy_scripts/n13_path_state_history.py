import json
import sys
from pathlib import Path
import numpy as np
import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_minute_phase import log

import n13_path_transition as exp

OUT = src.ROOT / "independent500_5576"
NAMES = "risk history recent shift reverse pure".split()


def observed(g, v, x):
    ok = (v > 0) & (g >= 0) & (x[:, :, :7] > 0).all((0, 2)) & np.isfinite(x[:, :, :7]).all((0, 2))
    a = x[:, ok].astype(float)
    hit = (a[4, :, 3] * a[4, :, 6] > 1.03 * a[0, :, 1] * a[0, :, 6]).astype(float)
    ids = g[ok]
    group = np.bincount(ids, minlength=24)
    hits = np.bincount(ids, weights=hit, minlength=24)
    den = group.reshape(4, 6).sum(1)
    base = hits.reshape(4, 6).sum(1) / np.maximum(1, den)
    return np.where(
        group >= 10,
        (hits / np.maximum(group, 1) - base.repeat(6)) / max(0.05, hit.mean() if len(hit) else 0),
        np.nan,
    )


def select(hist, g, v, sym):
    def avg(x, n):
        m = np.isfinite(x).sum(0)
        rate = np.where(m >= n, np.nansum(x, axis=0) / np.maximum(1, m), 0)
        return np.r_[rate, 0], np.r_[m >= n, False]

    ids = np.flatnonzero(v > 0)
    base = v[ids]
    state = g[ids]

    def top(score):
        return ids[np.lexsort((sym[ids], -base, -score))[:500]]

    h, _ = avg(hist, 84)
    recent, ok = avg(hist[-21:], 7)
    past, valid = avg(hist[:-21], 77)
    change = np.where(ok & valid, recent - past, 0)
    return np.stack(
        [
            top(base),
            *[top(base + np.clip(0.4 * q[state], -0.25, 0.25)) for q in [h, recent, change, -h]],
            top(h[state]),
        ]
    )


def freeze(p):
    src.audit(p)
    panel = np.load(src.ROOT / src.PERIODS[p])
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    f = src.file(5568, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    sym = z["symbols"]
    v = z["vol"]
    np.testing.assert_equal(panel["days"], z["days"])
    np.testing.assert_equal(panel["symbols"], sym)
    np.testing.assert_equal(z["blocked"], np.load(src.file(5353, p))["ranks"].any(1))
    g = exp.states(data)[0][61:]
    hist = np.full((len(v), 24), np.nan)
    orders = []
    for i in range(len(v)):
        if i % 300 == 0:
            log(p, i)
        j = i - 6
        if j >= 0:
            hist[j] = observed(g[j], v[j], data[62 + j : 67 + j])
        orders.append(select(hist[max(0, i - 257) : max(0, i - 5)], g[i], v[i], sym))
        if i in (100, 400, 900):
            prefix = data[: 62 + i]
            states = exp.states(prefix)[0][61:]
            old = np.stack(
                [
                    observed(states[k], v[k], prefix[62 + k : 67 + k])
                    for k in range(max(0, i - 257), i - 5)
                ]
            )
            np.testing.assert_equal(select(old, states[i], v[i], sym), orders[-1])
    orders = np.asarray(orders)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert not z["blocked"][np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    target = OUT / f"{p}.npz"
    np.savez(
        target, orders=orders, **{k: z[k] for k in ["vol", "groups", "symbols", "days", "blocked"]}
    )
    target.with_suffix(".sha").write_text(src.sha(target))
    log(p, "frozen")


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary="history",
                state=src.sha(Path(exp.__file__)),
                script=src.sha(Path(__file__)),
                inputs={p: src.audit(p) + [src.sha(src.file(5568, p))] for p in src.PERIODS},
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
