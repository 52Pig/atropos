"""Open interest and lagged equity response."""

import json
import sys
from pathlib import Path

import n13_path_symmetry as diag
import n13_peer_partition as src
import numpy as np
import pandas as pd
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5560"
NAMES = "risk net inverse building closing price interest persistent pure".split()


def shocks(frame, days):
    def panel(key):
        return (
            frame.pivot(index="day", columns="code", values=key)
            .loc[days, ["RB", "HC", "RU", "BU"]]
            .to_numpy(float)
        )

    mat = panel("maturity")
    same = mat[1:] == mat[:-1]
    assert np.isfinite(mat).all()
    assert (np.abs(panel("previous")[1:] - panel("settle")[:-1])[same] < 1e-8).all()
    oi = panel("interest")
    price = np.log(panel("settle") / panel("previous"))
    assert (oi > 0).all()
    p = np.where(same, np.clip(price[1:] / 0.02, -1, 1), 0)
    h = np.where(same, np.clip(np.diff(np.log(oi), axis=0) / 0.05, -1, 1), 0)
    a = (p * np.maximum(h, 0)).mean(1)
    b = (p * np.maximum(-h, 0)).mean(1)
    return np.vstack([np.zeros(5), np.column_stack([a - b, a, b, p.mean(1), h.mean(1)])])


def response(x, y):
    good = np.isfinite(y)
    num = np.einsum("ij,ik->jk", x, np.where(good, y, 0), optimize=False)
    den = np.einsum("ij,ik->jk", abs(x), good.astype(float), optimize=False)
    return num / (2 + den)


def select(i, x, r, v, sym):
    ids = np.flatnonzero(v > 0)
    tick = sym[ids]
    base = v[ids]

    def top(s):
        return ids[np.lexsort((tick, -base, -s))[:500]]

    start = max(1, i - 126)
    if i - 2 - start < 60:
        return np.tile(top(base), (len(NAMES), 1)), 0
    hist = x[start : i - 2]
    y = (r[start + 1 : i - 1] + r[start + 2 : i]) * 0.5
    valid = np.isfinite(y[:, ids]).sum(0) >= 60
    beta = response(hist, y)[:, ids]
    half = len(hist) // 2
    a = response(hist[:half, :1], y[:half])[0, ids]
    b = response(hist[half:, :1], y[half:])[0, ids]
    stable = np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0)
    shock = x[i - 2 : i].mean(0)
    raw = np.vstack([beta * shock[:, None], stable * shock[0]]).T
    raw[~valid] = np.nan
    ranks = pd.DataFrame(raw).rank(pct=True, method="average").to_numpy() - 0.5
    ranks[:, np.r_[shock, shock[0]] == 0] = 0
    net, building, closing, price, interest, persist = np.nan_to_num(ranks).T
    return np.stack(
        [
            *[
                top(base + 0.25 * q)
                for q in [0, net, -net, building, closing, price, interest, persist]
            ],
            top(net),
        ]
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
    q = src.file(5558, p).with_suffix(".csv")
    frame = pd.read_csv(q)
    x = shocks(frame, days)
    np.testing.assert_allclose(
        frame.change, np.log(frame.settle / frame.previous), rtol=0, atol=1e-12
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(data[61:, :, 3].astype(float) / data[61:, :, 0])
    r[(data[61:, :, 4] <= 0) | ~np.isfinite(r)] = np.nan
    r = np.clip((r - np.nanmedian(r, axis=1, keepdims=True)) / 0.04, -1, 1)
    for i, d in enumerate(days):
        if i % 300 == 0:
            log(p, i, d)
        picks, n = select(i, x, r, v[i], sym)
        orders.append(picks)
        audit.append([d, n])
    for i in (900, 400, 100):
        hist = shocks(frame[frame.day < days[i]], days[:i])
        np.testing.assert_equal(x[:i], hist)
        np.testing.assert_equal(select(i, hist, r[:i], v[i], sym)[0], orders[i])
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
                macro={p: src.sha(src.file(5558, p).with_suffix(".csv")) for p in src.PERIODS},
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
