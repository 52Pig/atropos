"""Industrial commodity state recurrence."""

import json
import sys
from pathlib import Path

import n13_path_symmetry as diag
import n13_peer_partition as src
import numpy as np
import pandas as pd
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5559"
NAMES = "risk similar reverse near far spread common history separated pure".split()


def observed(x, v, amt):
    ok = (v > 0) & np.isfinite(x).all((0, 2)) & (x > 0).all((0, 2))
    a = x[:, ok].astype(float)
    hit = (a[4, :, 3] * a[4, :, 6] > 1.03 * a[0, :, 1] * a[0, :, 6]).astype(float)
    g = 5 * (np.ceil(v[ok] * 10).astype(int) - 1) + np.ceil(amt[ok] * 5).astype(int) - 1
    assert g.min() >= 0 and g.max() < 50
    result = np.full(len(v), np.nan)
    result[ok] = (hit - np.bincount(g, weights=hit)[g] / np.bincount(g)[g]) / max(0.05, hit.mean())
    return result


def state(x):
    a, b, c, d = x.sum(0)
    return np.array([x.sum() / 4, a - b, c - d, (a + b - c - d) / 2])


def spaced(order):
    chosen = []
    for j in order:
        if all(abs(k - j) >= 5 for k in chosen):
            chosen.append(j)
            if len(chosen) == 24:
                break
    return np.asarray(chosen, int)


def select(i, v, sym, features, hist):
    ids = np.flatnonzero(v > 0)
    base = v[ids]
    tick = sym[ids]

    def top(s):
        return ids[np.lexsort((tick, -base, -s))[:500]]

    js = np.arange(max(5, i - 257), i - 5)
    if len(js) < 84:
        return np.tile(top(base), (len(NAMES), 1)), [len(js), 0, 0, 0]
    z = features[js]
    dist = ((z - features[i]) / np.maximum(0.005, z.std(0))) ** 2

    def take(idx):
        values = hist[idx]
        n = np.isfinite(values).sum(0)
        return np.where(n >= 8, np.nansum(values, 0) / (24 + n), 0)[ids], n[ids]

    def pair(d, separate=False):
        first = js[np.lexsort((js, d))]
        last = js[np.lexsort((js, -d))]
        a, b = (spaced(first), spaced(last)) if separate else (first[:24], last[:24])
        u, na = take(a)
        w, nb = take(b)
        return u, w, ((na >= 8) & (nb >= 8)).sum(), len(a), len(b)

    total = dist.sum(1)
    near, far, count, _, _ = pair(total)
    s1, s2, *_ = pair(dist[:, 1:].sum(1))
    c1, c2, *_ = pair(dist[:, 0])
    d1, d2, _, na, nb = pair(total, True)
    main = near - far
    terms = [0, main, -main, near, far, s1 - s2, c1 - c2, take(js)[0], d1 - d2]
    return np.stack([*[top(base + np.clip(0.4 * t, -0.25, 0.25)) for t in terms], top(main)]), [
        len(js),
        count,
        na,
        nb,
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
    amt = np.load(src.file(2124, p))["stats"][:, 2]
    q = src.file(5558, p)
    assert src.sha(q) == q.with_suffix(".sha").read_text()
    macro = np.load(q)
    np.testing.assert_equal(days, macro["days"])
    change = macro["change"]
    assert np.isfinite(change).all()
    features = np.full((len(days), 4), np.nan)
    hist = np.full(v.shape, np.nan)
    for i, d in enumerate(days):
        if i >= 5:
            features[i] = state(change[i - 5 : i])
        j = i - 6
        if j >= 5:
            hist[j] = observed(data[62 + j : 67 + j, :, :7], v[j], amt[j])
        picks, counts = select(i, v[i], sym, features, hist)
        orders.append(picks)
        audit.append([d, *counts])
        if i % 300 == 0:
            log(p, i, d)
    for i in (900, 400, 100):
        change[i:] = 999
        data[i + 62 :] = np.nan
        earlier = np.full_like(features, np.nan)
        completed = np.full_like(hist, np.nan)
        for j in range(5, i + 1):
            earlier[j] = state(change[j - 5 : j])
            if j <= i - 6:
                completed[j] = observed(data[62 + j : 67 + j, :, :7], v[j], amt[j])
        np.testing.assert_equal(select(i, v[i], sym, earlier, completed)[0], orders[i])
    orders = np.stack(orders)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert not blocked[np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    df = pd.DataFrame(audit, columns="day starts usable near_n far_n".split())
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
                macro={p: src.sha(src.file(5558, p)) for p in src.PERIODS},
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
