import json
from pathlib import Path
import numpy as np
import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5677"
NAMES = "risk adaptive inverse latest long spaced tier".split()


def effects(st, v):
    out = np.zeros((len(v), 10, 5))
    for t in range(13, len(v)):
        j = t - 6
        ok = (v[j] > 0) & (st[j] >= 0) & (st[t] >= 0)
        g = np.ceil(v[j, ok] * 10).astype(int) - 1
        codes = g * 4 + st[j, ok]
        e = st[t, ok] % 2
        n = np.bincount(codes, minlength=40).reshape(10, 4)
        h = np.bincount(codes, weights=e, minlength=40).reshape(10, 4)
        mean = h.sum(1) / np.maximum(n.sum(1), 1)
        out[t, :, :4] = (h - n * mean[:, None]) / (n + 30)
        out[t, :, 4] = mean
    return out


def select(i, st, v, base, sym, obs):
    if i < 72:
        return np.tile(base, (6, 1))
    ok = v > 0
    ok[base] = False
    ids = np.flatnonzero(ok)
    full = np.r_[base, ids[np.lexsort((sym[ids], -v[ids]))]]
    group = np.ceil(v[full] * 10).astype(int) - 1
    status = st[full]
    a = obs[i - 59 : i + 1]
    recent = a[-20:].mean(0)
    long = a.mean(0)
    tier = np.repeat((recent[:, 4:] - long[:, 4:]), 5, axis=1)
    signals = np.stack([recent, -recent, a[-1], long, a[4::5].mean(0), tier])[:, group, status]
    signals[:, status < 0] = 0
    score = np.clip(signals / 0.05, -1, 1) * 100 - np.arange(len(full))
    return full[np.argsort(-score, axis=1, kind="stable")[:, :500]]


def freeze(p):
    f = src.file(5671, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    assert src.read(f.parent / "plan.json")["inputs"][p] == src.audit(p) + [
        src.sha(src.file(k, p)) for k in (4310, 5568, 5589, 5222)
    ]
    z = np.load(f)
    st, v, sym = z["states"], z["vol"], z["symbols"]
    np.testing.assert_array_equal(z["blocked"], np.load(src.file(5353, p))["ranks"].any(1))
    b = src.file(4310, p)
    assert src.sha(b) == src.read(b.with_suffix(".json"))[0]
    base = np.load(b)["orders"][:, src.read(b.parent / "plan.json")["names"].index("steadyTilt")]
    assert (v[np.arange(len(v))[:, None], base] > 0).all()
    obs = effects(st, v)
    orders = np.empty((len(v), len(NAMES), 500), np.int32)
    orders[:, 0] = z["orders"][:, 0]
    for i in range(len(v)):
        orders[i, 1:] = select(i, st[i], v[i], base[i], sym, obs)
        if i in [100, 600, 1000]:
            prefix = effects(st[: i + 1], v[: i + 1])
            np.testing.assert_array_equal(prefix, obs[: i + 1])
            np.testing.assert_array_equal(
                orders[i, 1:], select(i, st[i], v[i], base[i], sym, prefix)
            )
            log(p, i)
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    assert not z["blocked"][np.arange(len(v))[:, None, None], orders].any()
    assert (v[np.arange(len(v))[:, None, None], orders] > 0).all()
    target = OUT / f"{p}.npz"
    np.savez(
        target, orders=orders, **{k: z[k] for k in ["days", "symbols", "blocked", "vol", "groups"]}
    )
    target.with_suffix(".sha").write_text(src.sha(target))


if __name__ == "__main__":
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary=NAMES[1],
                script=src.sha(Path(__file__)),
                inputs={p: [src.sha(src.file(k, p)) for k in (5671, 4310)] for p in src.PERIODS},
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
