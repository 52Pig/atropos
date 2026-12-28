"""Price and amount at the closing boundary. Freeze both intervals before labels."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import n13_phase_test as old
import n13_closing_slice as minute
from n13_phase_test import src, diag, rank, average

OUT = src.ROOT / "independent500_5686"
NAMES = "risk response inverse lead persistence change unweighted pure".split()


def signal(x):
    p, q, a, b, r = x.transpose(2, 0, 1)
    s = p * (a + 0.5)
    lead = q * (b + 0.5)
    h = s[:-1] * r[1:]
    hbar = average(h, 12)
    main = s[-1] * hbar
    signals = np.column_stack(
        [
            main,
            -main,
            lead[-1] * average(lead[:-1] * r[1:], 12),
            hbar,
            s[-1] * (average(h[-5:], 4) - average(h[:-5], 9)),
            p[-1] * average(p[:-1] * r[1:], 12),
        ]
    )
    signals[~np.isfinite(p[-1])] = np.nan
    return rank(signals)


def select(x, i, sym, v):
    ids = np.flatnonzero(v > 0)
    base = v[ids]
    tick = sym[ids]

    def top(score):
        return ids[np.lexsort((tick, -base, -score))[:500]]

    scores = signal(x[max(0, i - 20) : i + 1, ids])
    ref = top(base)
    orders = [ref, *[top(base + 0.25 * np.nan_to_num(q)) for q in scores.T]]
    counts = []
    for j in [0]:
        q = scores[:, j]
        valid = np.isfinite(q)
        counts.append(int(valid.sum()))
        orders.append(top(np.where(valid, q, -1)) if counts[-1] >= 500 else ref)
    return np.stack(orders), counts


def freeze(p, act, plan):
    f = src.file(5518, p)
    assert [src.sha(f), *src.audit(p)] == plan["inputs"][p]
    z = np.load(f)
    days, sym, v, blocked = [z[k] for k in ["days", "symbols", "vol", "blocked"]]
    np.testing.assert_equal(blocked, np.load(src.file(5353, p))["ranks"].any(1))

    panel = np.load(src.ROOT / src.PERIODS[p])
    np.testing.assert_equal(panel["days"], days)
    np.testing.assert_equal(panel["symbols"], sym)
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        np.testing.assert_equal(bj["days"], days)
        data[61:, bj["allcol"], :7] = bj["combined"]
    x = np.full((*v.shape, 5), np.nan, np.float32)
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
            x[i, ids, :4] = rank(values[:, [0, 1, 3, 4]])
        t = 61 + i
        op = data[t, :, 0].astype(float) * data[t, :, 6]
        prev = data[t - 1, :, 3].astype(float) * data[t - 1, :, 6]
        ok = (v[i] > 0) & np.isfinite(op) & np.isfinite(prev) & (op > 0) & (prev > 0)
        x[i, ok, 4] = rank(np.log(op[ok] / prev[ok])[:, None])[:, 0]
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
    df = pd.DataFrame(audit, columns="day total missing usable share last_share flat".split())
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
