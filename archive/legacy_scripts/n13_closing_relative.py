"""Price and amount at the closing boundary. Freeze both intervals before labels."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import n13_phase_test as old
import n13_closing_slice as minute
from n13_phase_test import src, diag, rank, average

OUT = src.ROOT / "independent500_5688"
NAMES = "risk surprise habitual low reverse lead opening both".split()


def select(x, i, sym, v, ref):
    ids = np.flatnonzero(v > 0)
    assert len(ids) >= 800 and (v[ref] > 0).all()
    outside = ids[~np.isin(ids, ref)]
    extra = outside[np.lexsort((sym[outside], -v[outside]))[:300]]
    pool = np.r_[ref[200:], extra]
    h = average(x[max(0, i - 20) : i, pool], 12)
    cur = x[i, pool]
    a = h[:, 0]
    b = cur[:, 0]
    d = h - cur
    raw = np.column_stack([a - b, -a, -b, b - a, d[:, 1], d[:, 2], -np.maximum(a, b)])
    raw[~np.isfinite(b), :4] = np.nan
    tilt = np.nan_to_num(rank(raw))
    orders = [ref]
    for col in tilt.T:
        order = np.argsort(np.arange(600) - 200 * col, kind="stable")
        orders.append(np.r_[ref[:200], pool[order[:300]]])
    return np.stack(orders), np.isfinite(raw).sum(0).tolist()


def freeze(p, act, plan):
    f = src.file(5518, p)
    assert [src.sha(f), *src.audit(p)] == plan["inputs"][p]
    z = np.load(f)
    days, sym, v, blocked = [z[k] for k in ["days", "symbols", "vol", "blocked"]]
    np.testing.assert_equal(blocked, np.load(src.file(5353, p))["ranks"].any(1))

    ref = src.file(4310, p)
    assert src.sha(ref) == src.read(ref.with_suffix(".json"))[0] == plan["refs"][p]
    zref = np.load(ref)
    np.testing.assert_equal(days, zref["days"])
    base = zref["orders"][:, src.read(ref.parent / "plan.json")["names"].index("steadyTilt")]
    x = np.full((*v.shape, 3), np.nan, np.float32)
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
            u = values[:, [3, 4, 10]]
            x[i, ids] = rank(np.where(u > 0, u, np.nan))
        picks, counts = select(x, i, sym, v[i], base[i])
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
    np.testing.assert_equal(orders[:, 0], base)
    assert not blocked[np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    for i in (900, 400, 100):
        x[i + 1 :] = 99
        np.testing.assert_equal(select(x, i, sym, v[i], base[i])[0], orders[i])
    df = pd.DataFrame(
        audit,
        columns="day total missing surprise habitual low reverse lead opening both share last_share flat".split(),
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
    plan["refs"] = {p: src.sha(src.file(4310, p)) for p in src.PERIODS}
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                refs=plan["refs"],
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
