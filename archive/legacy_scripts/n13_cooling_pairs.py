"""Within-stratum replacements for the independent 500 names."""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_separate_runs import inputs
import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5658"
NAMES = "risk matched today either volatility high reverse".split()


def paired(b, other, group, hot, cold, high=None):
    pos = np.flatnonzero(hot[b])[::-1]
    if high is not None:
        pos = pos[np.argsort(-high[b[pos]], kind="stable")]
    out = b.copy()
    supply = other[cold[other]]
    counts = np.bincount(group[supply], minlength=30)
    pool = supply[np.argsort(group[supply], kind="stable")]
    keys = group[b[pos]]
    pos = pos[np.argsort(keys, kind="stable")]
    keys = group[b[pos]]
    within = (
        np.arange(len(pos))
        - (np.cumsum(np.bincount(keys, minlength=30)) - np.bincount(keys, minlength=30))[keys]
    )
    valid = within < counts[keys]
    out[pos[valid]] = pool[((counts.cumsum() - counts)[keys] + within)[valid]]
    assert np.array_equal(group[out], group[b])
    return out


def replay(base, vol, sym, group, seg):
    result = np.empty((len(base), len(NAMES), 500), np.int32)
    for i, b in enumerate(base):
        ids = np.flatnonzero(vol[i] > 0)
        rank = ids[np.lexsort((sym[ids], -vol[i, ids]))]
        other = rank[~np.isin(rank, b)]
        day, prev = seg[:2, i] >= 2
        hot = day & prev
        cold = ~(day | prev)
        g = group[i] // 2
        result[i] = np.stack(
            [
                rank[:500],
                paired(b, other, g, hot, cold),
                paired(b, other, g, day, ~day),
                paired(b, other, g, day | prev, cold),
                paired(b, other, g // 3, hot, cold),
                paired(b, other, g, hot, cold, vol[i]),
                paired(b, other, g, cold, hot),
            ]
        )
    return result


def freeze(p):
    z, x, _, _, base = inputs(p)
    f = src.file(5655, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    a = np.load(f)
    np.testing.assert_equal(a["days"], z["days"])
    g, seg = a["group"], a["seg"][:2]
    sym = z["symbols"]
    v = z["vol"]
    ok = v > 0
    np.testing.assert_equal(g >= 0, ok)
    np.testing.assert_equal(
        g[ok] // 2, (3 * (np.ceil(10 * v[ok]) - 1) + np.ceil(3 * x[:, 2][ok]) - 1)
    )
    orders = replay(base, v, sym, g, seg)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert ok[np.arange(len(g))[:, None, None], orders].all()
    seg[:, 600:] = 0
    changed = replay(base[:601], v[:601], sym, g[:601], seg[:, :601])
    np.testing.assert_equal(changed[:600], orders[:600])
    assert (changed[600] != orders[600]).any()
    assert not z["blocked"][np.arange(len(g))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    out = OUT / f"{p}.npz"
    np.savez(
        out,
        orders=orders,
        **{k: z[k] for k in ["vol", "blocked", "days", "symbols", "groups"]},
    )
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen")


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary="matched",
                script=src.sha(Path(__file__)),
                inputs={
                    p: src.audit(p)
                    + [src.sha(src.file(k, p)) for k in (4310, 5568, 5589, 5222, 5655)]
                    for p in src.PERIODS
                },
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)

        df = pd.read_csv(OUT / f"{p}_daily.csv")
        assert df.miss.min() > 0
        groups = pd.cut(df.miss, [0, 250, 500, 1000, np.inf])
        tab = df.groupby(groups, observed=True)[["control"] + [n + "_500" for n in NAMES]].mean()
        tab["days"] = groups.value_counts()
        tab.to_csv(OUT / f"{p}_bands_miss.csv")
        log(p, tab[["days", "control", "matched_500"]].to_string())

        ref = src.file(5657, p)
        assert src.sha(ref) == ref.with_suffix(".sha").read_text()
        a = np.load(ref)
        names = src.read(ref.parent / "plan.json")["names"]
        z = a["orders"]
        main, guard = [z[:, names.index(n)] for n in ("both", "guarded")]
        cnt = np.sum(np.sort(main, axis=1) != np.sort(guard, axis=1), axis=1)
        history = np.load(src.ROOT / "independent500_10" / p / "history.npz")
        y = history["label"] == 1
        h, g = [np.take_along_axis(y, o, 1).sum(1) for o in (main, guard)]
        log(p, "boundary days", (cnt > 0).sum(), "net hits guard", int((g - h).sum()))
        rates = {"both": h / df.miss, "guarded": g / df.miss}
        for j, n in enumerate(NAMES):
            pick = np.load(OUT / f"{p}.npz")["orders"][:, j]
            rates[n] = np.take_along_axis(y, pick, 1).sum(1) / df.miss
            np.testing.assert_allclose(rates[n], df[n + "_500"], atol=1e-12)
        records = []
        for key, series in rates.items():
            delta = series - df.control
            hits = np.rint(delta * df.miss)
            inv = 1 / df.miss
            first = hits.mean() * inv.mean()
            cov = ((hits - hits.mean()) * (inv - inv.mean())).mean()
            np.testing.assert_allclose(first + cov, delta.mean(), atol=1e-12)
            records.append([key, hits.mean(), first, cov, delta.mean()])
        pd.DataFrame(records, columns="name hits direct covariance net".split()).to_csv(
            OUT / f"{p}_components.csv", index=False
        )
