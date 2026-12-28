import json
import sys
from pathlib import Path
import numpy as np
import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5570"
NAMES = "risk position low volatility combined improve fine".split()


def within(x):
    seq = np.arange(len(x))
    return seq - np.maximum.accumulate(np.where(np.r_[True, x[1:] != x[:-1]], seq, 0))


def match(g, base, ext, score, v, s, improve=False):
    qty = np.bincount(g[base], minlength=100)
    limit = np.minimum(qty * 2 // 5, np.bincount(g[ext], minlength=100))
    slots = np.argsort(g[base], kind="stable")
    group = g[base[slots]]
    slots = slots[within(group) >= qty[group] - limit[group]]
    ids = ext[np.lexsort((s[ext], -v[ext], -score[ext], g[ext]))]
    ids = ids[within(g[ids]) < limit[g[ids]]]
    assert np.array_equal(g[base[slots]], g[ids])
    if improve:
        ok = score[ids] > score[base[slots]]
        slots, ids = slots[ok], ids[ok]
    ret = base.copy()
    ret[slots] = ids
    return ret


def freeze(p):
    src.audit(p)
    f = src.file(5568, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    a = np.load(f)
    v = np.load(src.file(2124, p))["stats"]
    ref = src.file(4310, p)
    assert src.sha(ref) == src.read(ref.with_suffix(".json"))[0]
    ctrl = np.load(ref)["orders"][
        :, src.read(ref.parent / "plan.json")["names"].index("steadyTilt")
    ]
    sym = a["symbols"]
    risk = a["orders"][:, 0]
    outside = (a["votes"] == 0) & (v[:, 0] > 0)
    orders = []
    for i, row in enumerate(v):
        if i % 400 == 0:
            log(p, i)
        vol, amt, pos = row[[0, 2, 6]]
        base = ctrl[i]
        ext = np.flatnonzero(outside[i])
        assert (vol[base] > 0).all() and not outside[i, base].any()

        def bins(k):
            return (np.ceil(vol * k) * 5 + np.ceil(amt * 5) - 6).astype(int)

        g = bins(5)
        picks = [risk[i]]
        for score in [pos, -pos, vol, vol + pos]:
            picks.append(match(g, base, ext, score, vol, sym))
        picks.append(match(g, base, ext, vol + pos, vol, sym, True))
        picks.append(match(bins(20), base, ext, pos, vol, sym))
        orders.append(picks)
    orders = np.asarray(orders)
    assert not a["blocked"][np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    f = OUT / f"{p}.npz"
    np.savez(f, orders=orders, **{k: a[k] for k in ["vol", "symbols", "groups", "days", "blocked"]})
    f.with_suffix(".sha").write_text(src.sha(f))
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
                inputs={
                    p: [src.sha(src.file(k, p)) for k in [5568, 2124, 4310]] for p in src.PERIODS
                },
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
