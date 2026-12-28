"""Historical within-stratum entry cost exchange."""

import json
import sys
from pathlib import Path

import n13_path_symmetry as diag
import n13_peer_partition as src
import numpy as np
import pandas as pd
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5545"
NAMES = "risk paired reverse cost interaction continuation actual pure".split()


def observation(data, v, amt, sym):
    ok = (v > 0) & np.isfinite(data).all((0, 2)) & (data > 0).all((0, 2))
    ids = np.flatnonzero(ok)
    group = (np.ceil(v[ids] * 10).astype(int) - 1) * 5 + np.ceil(amt[ids] * 5).astype(int) - 1
    assert group.min() >= 0 and group.max() < 50
    order = np.lexsort((sym[ids], group))
    g = group[order]
    counts = np.bincount(g)
    take = counts[g] >= 9
    ids = ids[order[take]]
    groups = g[take]
    n = counts[groups]
    start = np.r_[0, np.cumsum(counts * (counts >= 9))][groups]
    pos = np.arange(len(ids)) - start
    swap = start + (pos + np.arange(1, 9)[:, None] * n // 9) % n
    assert (groups[swap] == groups).all() and (swap != np.arange(len(ids))).all()
    first = data[0, ids].astype(float)
    end = data[-1, ids].astype(float)
    cost = np.log(first[:, 1] / first[:, 3])
    gross = np.log(end[:, 3] * end[:, 6] / (first[:, 3] * first[:, 6]))
    line = np.log(1.03)
    actual = (gross - cost > line).astype(float)
    avg = np.bincount(groups, weights=actual)[groups] / n
    b = (gross - cost[swap] > line).mean(0)
    a = (gross[swap] - cost > line).mean(0)
    value = np.stack([actual - b, a - avg, b - avg, actual - avg], axis=1) / max(
        0.05, actual.mean()
    )
    delta = np.zeros((len(sym), 5))
    delta[ids, :4] = value
    delta[ids, 4] = 1
    return delta


def select(total, v, sym):
    ids = np.flatnonzero(v > 0)
    base = v[ids]
    count = total[ids, 4]
    valid = count >= 40
    paired, cost, cont, actual = np.where(
        valid[:, None], total[ids, :4] / (60 + count[:, None]), 0
    ).T

    def top(s):
        return ids[np.lexsort((sym[ids], -base, -s))[:500]]

    terms = [0, paired, -paired, cost, paired - cost, cont, actual]
    return np.stack(
        [*[top(base + np.clip(0.3 * t, -0.15, 0.15)) for t in terms], top(paired)]
    ), valid.sum()


def freeze(p, inputs):
    f = src.file(5518, p)
    assert inputs == [src.sha(f), *src.audit(p)]
    z = np.load(f)
    days, sym, v, blocked, groups = [z[k] for k in ("days", "symbols", "vol", "blocked", "groups")]
    panel = np.load(src.ROOT / src.PERIODS[p])
    np.testing.assert_equal(days, panel["days"])
    np.testing.assert_equal(sym, panel["symbols"])
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    np.testing.assert_equal(blocked, np.load(src.file(5353, p))["ranks"].any(1))
    orders = []
    audit = []
    amt = np.load(src.file(2124, p))["stats"][:, 2]
    total = np.zeros((len(sym), 5))
    history = np.zeros((252, len(sym), 5))
    for i, d in enumerate(days):
        j = i - 6
        if j >= 0:
            slot = j % 252
            total -= history[slot]
            history[slot] = observation(data[62 + j : 67 + j, :, :7], v[j], amt[j], sym)
            total += history[slot]
        picks, count = select(total, v[i], sym)
        orders.append(picks)
        audit.append([d, count])
        if i in (100, 400, 900):
            past = data[: 61 + i].copy()
            chk = np.zeros_like(total)
            for k in range(max(0, i - 257), i - 5):
                chk += observation(past[62 + k : 67 + k, :, :7], v[k], amt[k], sym)
            np.testing.assert_allclose(chk, total, atol=1e-10)
            np.testing.assert_equal(select(chk, v[i], sym)[0], picks)
        if i % 250 == 0:
            log(p, i, d)
    orders = np.stack(orders)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert not blocked[np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    df = pd.DataFrame(audit, columns="day usable".split())
    df.to_csv(OUT / f"{p}_audit.csv", index=False)
    target = OUT / f"{p}.npz"
    np.savez(target, orders=orders, vol=v, blocked=blocked, days=days, symbols=sym, groups=groups)
    target.with_suffix(".sha").write_text(src.sha(target))
    log(p, "frozen", df.mean(numeric_only=True).to_dict())


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    inputs = src.read(src.ROOT / "independent500_5536/plan.json")["inputs"]
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                inputs=inputs,
                primary=NAMES[1],
                scripts=[src.sha(Path(x)) for x in [__file__, src.__file__, diag.__file__]],
                k=[300, 400, 500],
                target=0.3,
            )
        )
    )
    for p in src.PERIODS:
        freeze(p, inputs[p])
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
