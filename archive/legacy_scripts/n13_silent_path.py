import json
import sys
from pathlib import Path
import numpy as np

import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5588"
NAMES = "risk silent listed both minimum geometric tilt".split()


def grouping(x, h):
    band = np.ceil(x[:, 0] * 10).astype(int) - 1
    rank = np.where((h > 100) & (h <= 500), 0, np.where((h > 500) & (h <= 1500), 1, 2))
    return (
        ((band * 3 + rank) * 3 + np.ceil(x[:, 2] * 3).astype(int) - 1) * 3
        + np.ceil(x[:, 6] * 3).astype(int)
        - 1
    )


def observed(j, group, b, v, data):
    a = data[j + 62 : j + 67, :, :7]
    assert len(a) == 5
    ok = (v[j] > 0) & (a > 0).all((0, 2)) & np.isfinite(a).all((0, 2))
    x = a[:, ok].astype(float)
    event = x[4, :, 3] * x[4, :, 6] > 1.03 * x[0, :, 1] * x[0, :, 6]
    listed = b[j + 1 : j + 6, ok].any(0)
    w = event / max(0.05, event.mean())
    return np.stack(
        [
            np.bincount(group[j, ok], weights=z, minlength=270)
            for z in [np.ones(len(w)), w * ~listed, w * listed]
        ]
    )


def select(i, group, v, sym, total):
    ids = np.flatnonzero(v[i] > 0)
    base = v[i, ids]

    def top(s):
        return ids[np.lexsort((sym[ids], -base, -s))[:500]]

    if i < 70:
        return np.tile(top(base), (len(NAMES), 1))
    broad = total.reshape(3, 10, 27).sum(2)
    prior = (broad[1:] / np.maximum(broad[0], 1)).repeat(27, axis=1)
    prob = (total[1:] + 500 * prior) / (total[0] + 500)
    g = group[i, ids]
    a, c = prob[:, g]
    return np.stack(
        [
            top(s)
            for s in [
                base,
                a,
                c,
                a + c,
                np.minimum(a, c),
                np.sqrt(a * c),
                base + 0.25 * (a - prior[0, g]),
            ]
        ]
    )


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

    x = np.load(src.file(2124, p))["stats"]
    np.testing.assert_equal(x[:, 0], v)
    g = grouping(x, h)
    assert (g[v > 0] >= 0).all() and (g[v > 0] < 270).all()
    panel = np.load(src.ROOT / src.PERIODS[p])
    np.testing.assert_equal(panel["symbols"], sym)
    np.testing.assert_equal(panel["days"], z["days"])
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    buf = np.zeros((252, 3, 270))
    orders = []
    for i in range(len(h)):
        if i % 300 == 0:
            log(p, i)
        j = i - 6
        if j >= 5:
            buf[j % 252] = observed(j, g, b, v, data)
        orders.append(select(i, g, v, sym, buf.sum(0)))
        if i in (100, 400, 900):
            past = grouping(x[: i + 1], h[: i + 1])
            old = np.stack(
                [
                    observed(j, past, b[:i], v[:i], data[: 61 + i])
                    for j in range(max(5, i - 257), i - 5)
                ]
            )
            replay = np.zeros_like(buf)
            for j, a in enumerate(old, start=max(5, i - 257)):
                replay[j % 252] = a
            np.testing.assert_equal(replay, buf)
            np.testing.assert_equal(select(i, past, v[: i + 1], sym, replay.sum(0)), orders[-1])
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
                primary="silent",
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
