"""Conditional change in individual execution rhythm."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import n13_phase_test as old
import n13_phase_recover as rec
from n13_phase_test import src, diag, minute, rank, average

OUT = src.ROOT / "independent500_5542"
NAMES = "risk shock reverse rhythm volup bothup bothdown rotate repaired pure".split()


def signal(x):
    hist = x[:-1, :, 6:]
    mean = average(hist, 12)
    sd = np.sqrt(np.maximum(0, average(hist**2, 12) - mean**2))
    a, b = ((x[-1, :, 6:8] - mean[:, :2]) / np.maximum(0.1, sd[:, :2])).T
    v = np.maximum(0, x[-1, :, 8] - mean[:, 2])
    r = np.minimum(abs(a), abs(b))
    main = r * v
    return np.column_stack(
        [
            rank(np.column_stack([main, -main, r, v, np.minimum(a, b), np.minimum(-a, -b), b - a])),
            old.scores(x[-20:, :, :6])[:, 0],
        ]
    )


def select(x, i, sym):
    ids = np.flatnonzero(x[i, :, 8] > 0)
    base = x[i, ids, 8]
    tick = sym[ids]

    def top(s):
        return ids[np.lexsort((tick, -base, -s))[:500]]

    sig = signal(x[max(0, i - 20) : i + 1, ids])
    valid = np.isfinite(sig[:, 0])
    ref = top(base)
    return np.stack(
        [
            ref,
            *[top(base + 0.2 * np.nan_to_num(q)) for q in sig.T],
            top(np.where(valid, sig[:, 0], -1)) if valid.sum() >= 500 else ref,
        ]
    ), valid.sum()


def freeze(p, act, plan):
    f = src.file(5518, p)
    assert [src.sha(f), *src.audit(p)] == plan["inputs"][p]
    z = np.load(f)
    days, sym, v, blocked = [z[k] for k in ["days", "symbols", "vol", "blocked"]]
    np.testing.assert_equal(blocked, np.load(src.file(5353, p))["ranks"].any(1))
    x = np.full((*v.shape, 9), np.nan, np.float32)
    x[:, :, 8] = np.where(v > 0, v, np.nan)
    orders = []
    audit = []
    dates = set(plan["dates"])
    for i, day in enumerate(days):
        d = day.replace("-", "")
        raw = minute.OUT / f"{d}.npz"
        fp = rec.OUT / raw.name if d in dates else raw
        assert src.sha(fp) == act["cache"][d]
        with np.load(fp) as a:
            ids = a["idx"]
            assert a["day"].item() == d and a["total"].item() == (v[i] > 0).sum()
            assert np.unique(ids).size == len(ids) and (v[i, ids] > 0).all()
            if d in dates:
                with np.load(raw) as prior:
                    assert np.isin(prior["idx"], ids).all() and prior["sha"] == a["sha"]
                    delta = len(ids) - len(prior["idx"])
            else:
                delta = 0
            x[i, ids, :8] = rank(a["out"])
        picks, n = select(x, i, sym)
        orders.append(picks)
        audit.append([day, delta, (v[i] > 0).sum() - len(ids), n])
        if i % 250 == 0:
            minute.log(p, i, day)
    orders = np.stack(orders)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert not blocked[np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    for i in (900, 400, 100):
        x[i + 1 :] = 99
        np.testing.assert_equal(select(x, i, sym)[0], orders[i])
    df = pd.DataFrame(audit, columns="day recovered missing usable".split())
    df.to_csv(OUT / f"{p}_audit.csv", index=False)
    target = OUT / f"{p}.npz"
    np.savez(
        target, orders=orders, vol=v, blocked=blocked, days=days, symbols=sym, groups=z["groups"]
    )
    target.with_suffix(".sha").write_text(src.sha(target))
    minute.log(p, "frozen", df.sum(numeric_only=True).to_dict())


if __name__ == "__main__":
    minute.log(sys.argv)
    act = src.read(rec.OUT / "activation.json")
    plan = src.read(rec.OUT / "recovery.json")
    assert (
        act["plan"] == src.sha(rec.OUT / "recovery.json")
        and src.sha(Path(rec.__file__)) == plan["script"]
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
                activation=src.sha(rec.OUT / "activation.json"),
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
