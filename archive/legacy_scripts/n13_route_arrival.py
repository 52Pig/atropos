import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5586"
NAMES = "risk arrival inverse h1 others multi pure".split()


def state(j, h, b):
    r = h[j]
    group = np.where(r > 0, np.searchsorted([250, 500, 1000, 2000], r), 5)
    diff = h[j - 5].astype(int) - r
    change = np.select(
        [(r == 0) | (h[j - 5] == 0), diff >= 200, diff <= -200], [3, 0, 1], default=2
    )
    return 8 * group + 2 * change + b[j - 5 : j].any(0)


def observed(j, h, b, v, count):
    eligible = v[j] > 0
    ids = state(j, h, b)[eligible]
    after = b[j + 1 : j + 6, eligible]
    first = after.argmax(0)
    ix = np.flatnonzero(eligible)
    k = first + j + 1
    n = count[k, ix]
    inside = (h[k, ix] > 0) & (h[k, ix] <= 100)
    return np.stack(
        [
            np.bincount(ids, weights=flag, minlength=48)
            for flag in [np.ones(len(ix)), n > 0, inside, n > inside.astype(int), n >= 2]
        ]
    )


def select(i, h, b, v, sym, total):
    ids = np.flatnonzero(v[i] > 0)
    base = v[i, ids]

    def top(s):
        return ids[np.lexsort((sym[ids], -base, -s))[:500]]

    if i < 70:
        return np.tile(top(base), (len(NAMES), 1))
    n = total[0]
    probability = (total[1:] + 500 * total[1:].sum(1)[:, None] / n.sum()) / (n + 500)
    raw = probability[:, state(i, h, b)[ids]]
    a, c, d, e = pd.DataFrame(raw.T).rank(pct=True).to_numpy().T - 0.5
    return np.stack([*[top(base + 0.25 * s) for s in [0, a, -a, c, d, e]], top(a)])


def freeze(p):
    src.audit(p)
    f = src.file(5222, p)
    assert src.sha(f) == src.read(f.with_suffix(".json"))[0]
    h = np.load(f)["ranks"]
    r = np.load(src.file(5353, p))["ranks"]
    np.testing.assert_equal(np.where((h > 0) & (h <= 100), h, 0), r[:, 6])
    count = (r > 0).sum(1)
    b = count > 0
    q = src.file(5568, p)
    assert src.sha(q) == q.with_suffix(".sha").read_text()
    z = np.load(q)
    np.testing.assert_equal(z["days"], np.load(f)["days"])
    np.testing.assert_equal(z["days"], np.load(src.file(5353, p))["days"])
    np.testing.assert_equal(z["blocked"], b)
    v = z["vol"]
    sym = z["symbols"]
    buf = np.zeros((252, 5, 48))
    orders = []
    for i in range(len(h)):
        if i % 300 == 0:
            log(p, i)
        j = i - 6
        if j >= 5:
            buf[j % 252] = observed(j, h, b, v, count)
        orders.append(select(i, h, b, v, sym, buf.sum(0)))
        if i in (100, 400, 900):
            old = sum(
                observed(t, h[:i], b[:i], v[:i], count[:i]) for t in range(max(5, i - 257), i - 5)
            )
            np.testing.assert_equal(old, buf.sum(0))
            np.testing.assert_equal(
                select(i, h[: i + 1], b[: i + 1], v[: i + 1], sym, old), orders[-1]
            )
    orders = np.asarray(orders)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert not b[np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    out = OUT / f"{p}.npz"
    np.savez(
        out, orders=orders, **{k: z[k] for k in ["vol", "blocked", "days", "symbols", "groups"]}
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
                primary="arrival",
                script=src.sha(Path(__file__)),
                inputs={
                    p: src.audit(p) + [src.sha(src.file(k, p)) for k in [5568, 5222]]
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
