"""5717 Full-universe activation and breadth audit."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src
import n13_route_carry as shared
from n13_minute_phase import log


def select(i, data, v, sym, tail):
    ids = np.flatnonzero(v > 0)
    t = i + 61
    a = data[t - 20 : t + 1, ids, :7].astype(float)
    assert np.isfinite(a).all() and (a > 0).all()
    ret = abs(np.diff(np.log(a[:, :, 3] * a[:, :, 6]), axis=0))
    amt = a[1:, :, 5]

    def ratio(x, minimum):
        return np.median(x[-3:], axis=0) / np.maximum(minimum, np.median(x[:-3], axis=0))

    move, cash, risk = (
        pd.DataFrame(np.column_stack([ratio(ret, 0.003), ratio(amt, 0), v[ids]]))
        .rank(pct=True)
        .values.T
    )
    start = np.minimum(move, cash)
    far = np.ones(len(ids), bool)
    far[np.lexsort((sym[ids], -v[ids]))[:1000]] = False
    free = ~np.isin(ids, tail[:300])

    def mixed(x, limit):
        order = np.lexsort((sym[ids], -x, ~far if limit else np.zeros_like(far)))
        return np.r_[tail[:300], ids[order[free[order]][:200]]]

    def top(x):
        return ids[np.lexsort((sym[ids], -x))[:500]]

    return np.stack(
        [
            mixed(start, True),
            mixed(start, False),
            mixed(v[ids], True),
            top(start),
            top(start + risk),
            top(cash),
        ]
    )


def freeze(p, out, names, ref):
    log(p, "start")
    f = src.file(5518, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    days, sym, vol, blocked, groups = [
        z[k] for k in ("days", "symbols", "vol", "blocked", "groups")
    ]
    b = np.load(src.file(5353, p))
    np.testing.assert_equal(days, b["days"])
    np.testing.assert_equal(blocked, b["ranks"].any(1))
    panel = np.load(src.ROOT / src.PERIODS[p])
    np.testing.assert_equal(panel["days"], days)
    np.testing.assert_equal(panel["symbols"], sym)
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        np.testing.assert_equal(days, bj["days"])
        assert len(np.unique(bj["allcol"])) == len(bj["allcol"])
        data[61:, bj["allcol"], :7] = bj["combined"]

    ranks = b["ranks"]
    assert ranks.shape == (len(days), 7, len(sym)) and ranks.max() <= 100
    assert not ((vol > 0) & blocked).any()
    np.testing.assert_equal(days, np.load(ref)["days"])
    orders = np.empty((len(days), len(names), 500), dtype=np.uint16)
    orders[:, 0] = np.load(ref)["orders"]
    for i, v in enumerate(vol):
        if i % 250 == 0:
            log(p, i)
        orders[i, 1:] = select(i, data, v, sym, orders[i, 0])
        if i in (20, 600, 1100):
            np.testing.assert_equal(
                orders[i, 1:],
                select(i, data[: 62 + i], v, sym, orders[i, 0]),
            )
    assert not blocked[np.arange(len(days))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders.astype(int), axis=2), axis=2) > 0).all()
    f = out / f"{p}.npz"
    np.savez_compressed(f, days=days, orders=orders)
    f.with_suffix(".sha").write_text(src.sha(f))
    log(p, "frozen", f.stat().st_size)


def run(batch, variants):
    out = src.ROOT / f"independent500_{batch}"
    out.mkdir()
    names = ["tail", *variants.split()]
    top = src.ROOT / "retained_top3"
    summary = pd.read_csv(top / "summary.csv").set_index("file")
    refs = {p: top / f"tail_{p}.npz" for p in src.PERIODS}
    plan = dict(
        batch=batch,
        names=names,
        primary=names[1],
        k=[300, 400, 500],
        target=0.3,
        inputs={},
        scripts=[src.sha(Path(f)) for f in (__file__, shared.__file__, src.__file__)],
    )
    for p, f in refs.items():
        assert src.sha(f) == summary.loc[f.name, "sha256"]
        plan["inputs"][p] = [src.sha(f), src.sha(src.file(5518, p)), *src.audit(p)]
    (out / "plan.json").write_text(json.dumps(plan))
    for p, f in refs.items():
        freeze(p, out, names, f)
    for p in refs:
        shared.evaluate(p, out, names, batch)


if __name__ == "__main__":
    run(5717, "far open risk_far pure equal cash")
