"""Price and amount at the closing boundary. Freeze both intervals before labels."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import n13_phase_test as old
import n13_closing_slice as minute
from n13_phase_test import src, diag, rank, average

OUT = src.ROOT / "independent500_5692"
NAMES = "risk lag reverse lead group confirm week fake".split()


def peer(g, s):
    return (np.bincount(g, weights=s)[g] - s) / (np.bincount(g)[g] + 9)


def signal(x):
    a, b, c, t = x[-1].T
    lag = np.maximum(-t, 0)
    main = a * lag
    raw = np.column_stack(
        [main, -main, b * lag, a, a * np.maximum(t, 0), average(x[:, :, 0], 4) * lag, c * lag]
    )
    raw[~np.isfinite(a), 5] = np.nan
    return rank(raw)


def select(x, i, sym, v):
    ids = np.flatnonzero(v > 0)
    base = v[ids]
    tick = sym[ids]

    def top(score):
        return ids[np.lexsort((tick, -base, -score))[:500]]

    scores = signal(x[max(0, i - 4) : i + 1, ids])
    ref = top(base)
    orders = [ref, *[top(base + 0.25 * np.nan_to_num(q)) for q in scores.T]]
    return np.stack(orders), np.isfinite(scores).sum(0).tolist()


def freeze(p, act, plan):
    f = src.file(5518, p)
    assert [src.sha(f), *src.audit(p)] == plan["inputs"][p]
    z = np.load(f)
    days, sym, v, blocked = [z[k] for k in ["days", "symbols", "vol", "blocked"]]
    np.testing.assert_equal(blocked, np.load(src.file(5353, p))["ranks"].any(1))

    x = np.full((*v.shape, 4), np.nan, np.float32)
    groups = z["groups"]
    orders = []
    audit = []
    for i, day in enumerate(days):
        d = day.replace("-", "")
        fp = minute.OUT / f"{d}.npz"
        assert src.sha(fp) == act["cache"][d]
        with np.load(fp) as a:
            ids = a["idx"]
            values = a["out"]
            total = int(a["total"])
            assert a["day"].item() == d and total == (v[i] > 0).sum()
            assert len(np.unique(ids)) == len(ids) and (v[i, ids] > 0).all()
            assert values.shape == (len(ids), 11) and np.isfinite(values).all()
            assert (values[:, 3:7] >= 0).all() and (values[:, 3:6].sum(1) <= 1.000001).all()
            assert (values[:, 6] <= values[:, 3] + 1e-8).all()
            x[i, ids, 3] = rank(values[:, 7:8])[:, 0]
            for j in range(2):
                ok = (values[:, 3 + j] > 0) & (groups[i, ids] < 128)
                k = ids[ok]
                if not len(k):
                    continue
                s = np.sign(values[ok, j]) * (rank(values[ok, 3 + j : 4 + j])[:, 0] + 0.5)
                x[i, k, j] = peer(groups[i, k] // 2, s)
                if j == 0:
                    fake = np.argsort(np.argsort(sym[k])) % 64
                    x[i, k, 2] = peer(fake, s)
        picks, counts = select(x, i, sym, v[i])
        orders.append(picks)
        audit.append(
            [
                day,
                total,
                total - len(ids),
                *counts,
                np.mean(values[:, 3]),
                np.mean(values[:, 6]),
                np.mean(values[:, 0] == 0),
            ]
        )
        if i % 200 == 0:
            minute.log(p, i, day)
    orders = np.stack(orders)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert not blocked[np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    for i in (900, 400, 100):
        x[i + 1 :] = 99
        np.testing.assert_equal(select(x, i, sym, v[i])[0], orders[i])
    df = pd.DataFrame(
        audit,
        columns="day total missing lag reverse lead group confirm week fake share last_share flat".split(),
    )
    df.to_csv(OUT / f"{p}_audit.csv", index=False)
    target = OUT / f"{p}.npz"
    np.savez(
        target, orders=orders, vol=v, blocked=blocked, days=days, symbols=sym, groups=z["groups"]
    )
    target.with_suffix(".sha").write_text(src.sha(target))
    minute.log(p, "frozen", df.sum(numeric_only=True).to_dict())


if __name__ == "__main__":
    minute.log(sys.argv)
    act = src.read(minute.OUT / "activation.json")
    plan = src.read(minute.OUT / "plan.json")
    assert (
        act["plan"] == src.sha(minute.OUT / "plan.json")
        and src.sha(Path(minute.__file__)) == plan["script"]
    )
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary=NAMES[1],
                scripts=[
                    src.sha(Path(x)) for x in [__file__, old.__file__, src.__file__, diag.__file__]
                ],
                activation=src.sha(minute.OUT / "activation.json"),
                k=[300, 400, 500],
                target=0.3,
            )
        )
    )
    for p in src.PERIODS:
        freeze(p, act, plan)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
        df = pd.read_csv(OUT / f"{p}_daily.csv")
        df.groupby(df.day < "2018-08-20").mean(numeric_only=True).to_csv(OUT / f"{p}_regime.csv")
