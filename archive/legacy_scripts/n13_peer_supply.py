"""Trading availability shock among frozen historical peers."""

import json
import sys
from pathlib import Path

import n13_path_symmetry as diag
import n13_peer_partition as src
import numpy as np
import pandas as pd
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5544"
NAMES = "risk supply reverse up gap down today flat placebo pure".split()


def select(data, v, group, sym):
    ids = np.flatnonzero(v > 0)
    base = v[ids]
    tick = sym[ids]
    _, h, low, c, volume, a, factor = data[:, :, :7].transpose(2, 0, 1)
    valid = (volume > 0) & (a > 0) & (c > 0) & np.isfinite(c + volume + a)
    prev = np.stack([valid[k : k + 5].all(0) for k in range(3)])
    single = prev & valid[-3:] & (h[-3:] == low[-3:]) & (low[-3:] > 0)
    gap = prev & ~valid[-3:]
    adj = c * factor
    with np.errstate(invalid="ignore", divide="ignore"):
        change = adj[-3:] / adj[-4:-1] - 1
    single &= np.isfinite(change) & (adj[-4:-1] > 0)
    up = single & (change > 0.04)
    down = single & (change < -0.04)
    amt = np.minimum(3, a[-1, ids] / np.median(a[-6:-1, ids], axis=0))
    assert np.isfinite(amt).all() and (amt > 0).all()
    g = group // 2

    def share(event, placebo=False):
        j = g[ids]
        if placebo:
            j = np.where(j < 64, j ^ 1, 64)
        daily = []
        for x, mask in zip(event, prev[-len(event) :], strict=True):
            num = np.bincount(g, weights=x, minlength=65)[j] - (0 if placebo else x[ids])
            den = np.bincount(g, weights=mask, minlength=65)[j] + 10 - (0 if placebo else mask[ids])
            daily.append(np.where(j < 64, num / den, 0))
        return np.mean(daily, axis=0)

    join = up | gap
    w = share(join)

    def boost(x):
        return np.minimum(0.15, 2 * x * amt)

    main = boost(w)

    def top(s):
        return ids[np.lexsort((tick, -base, -s))[:500]]

    terms = [
        0,
        main,
        -main,
        boost(share(up)),
        boost(share(gap)),
        boost(share(down)),
        boost(share(join[-1:])),
        np.minimum(0.15, 2 * w),
        boost(share(join, True)),
    ]
    picks = np.stack([*[top(base + t) for t in terms], top(main)])
    return picks, [(e[-1] & (g < 64)).sum() for e in (up, gap, down)] + [
        (main > 0).sum(),
        np.isin(picks[1], ids[main > 0]).sum(),
    ]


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
    for i, d in enumerate(days):
        picks, counts = select(data[i + 54 : i + 62], v[i], groups[i], sym)
        orders.append(picks)
        audit.append([d, *counts])
        if i % 300 == 0:
            log(p, d, i)
    orders = np.stack(orders)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert not blocked[np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    for i in (900, 400, 100):
        data[i + 62 :] = 99
        np.testing.assert_equal(select(data[i + 54 : i + 62], v[i], groups[i], sym)[0], orders[i])
    df = pd.DataFrame(audit, columns="day up gap down supported chosen".split())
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
