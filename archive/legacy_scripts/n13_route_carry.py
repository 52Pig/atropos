"""N13 frozen lists compared with archived 5258 Tail. Research only."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log


def carry(c, amt, h):
    move = np.maximum(0.005, np.log(c[1:] / c[:-1]).std(0))
    confirm = np.minimum(2, np.median(amt[-5:], axis=0) / np.median(amt[:-5], axis=0))

    def component(mask):
        w = mask * amt
        avg = np.divide((w * c[:-1]).sum(0), w.sum(0), out=c[-1].copy(), where=w.sum(0) > 0)
        n = np.minimum(mask.sum(0) / 3, 1)
        return np.clip(np.log(c[-1] / avg) / move, -2, 2) * 0.5 * n, n

    plain, n = component(h.any(1))
    main = plain * confirm
    return [
        main,
        -main,
        plain,
        n,
        component(h[:, 6])[0] * confirm,
        component(h[:, :6].any(1))[0] * confirm,
    ]


def picks(i, data, ranks, v, sym, tail, fn, n):
    if i < 20:
        return np.tile(tail, (n, 1))
    ids = np.flatnonzero(v > 0)
    ids = ids[np.lexsort((sym[ids], -v[ids]))]
    assert (v[tail] > 0).all()
    ids = np.r_[tail, ids[~np.isin(ids, tail)]]
    t = i + 61
    a = data[t - 20 : t + 1, ids, :7].astype(float)
    ok = np.isfinite(a).all((0, 2)) & (a > 0).all((0, 2))
    c = a[:, ok, 3] * a[:, ok, 6]
    amt = a[:-1, ok, 5]
    h = ranks[i - 20 : i, :, ids[ok]] > 0
    signal = np.zeros((n, len(ids)))
    signal[:, ok] = fn(c, amt, h)
    assert np.isfinite(signal).all()
    return ids[np.argsort(np.arange(len(ids)) - 400 * signal, axis=1, kind="stable")[:, :500]]


def freeze(p, out, names, fn, ref):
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
        orders[i, 1:] = picks(i, data, ranks, v, sym, orders[i, 0], fn, len(names) - 1)
        if i in (20, 600, 1100):
            np.testing.assert_equal(
                orders[i, 1:],
                picks(i, data[: 62 + i], ranks[:i], v, sym, orders[i, 0], fn, len(names) - 1),
            )
    assert not blocked[np.arange(len(days))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders.astype(int), axis=2), axis=2) > 0).all()
    f = out / f"{p}.npz"
    np.savez_compressed(f, days=days, orders=orders)
    f.with_suffix(".sha").write_text(src.sha(f))
    log(p, "frozen", f.stat().st_size)


def evaluate(p, out, names, batch):
    f = out / f"{p}.npz"
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    a = z["orders"]
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    assert not (np.load(src.file(5353, p))["ranks"].any(1) & y).any()
    days = z["days"]
    rows = np.arange(len(m))[:, None]
    daily = pd.DataFrame(dict(day=days, miss=m))
    records = []
    deltas = []
    for k in [300, 400, 500]:
        base = np.zeros_like(y)
        base[rows, a[:, 0, :k]] = True
        old = (y & base).sum(1)
        for name, ids in zip(names[1:], a[:, 1:, :k].transpose(1, 0, 2), strict=True):
            hit = y[rows, ids]
            fresh = ~base[rows, ids]
            gain = (fresh & hit).sum(1)
            count = hit.sum(1)
            loss = old + gain - count
            rate = count / np.where(m, m, np.nan)
            delta = (count - old) / np.where(m, m, np.nan)
            daily[f"{name}_{k}"] = rate
            deltas.append(delta[m > 0])
            records.append(
                [
                    name,
                    k,
                    np.nanmean(rate),
                    count.mean(),
                    hit.mean(),
                    fresh.sum(1).mean(),
                    gain.mean(),
                    loss.mean(),
                    np.nanmean(delta),
                ]
            )
    diff = np.stack(deltas, 1)
    n = len(diff)
    rng = np.random.default_rng(batch)
    weights = np.empty((4000, n))
    for j in range(4000):
        ix = (rng.integers(n, size=((n + 19) // 20, 1)) + np.arange(20)) % n
        weights[j] = np.bincount(ix.ravel()[:n], minlength=n) / n
    width = np.quantile(np.max(abs(weights @ diff - diff.mean(0)), axis=1), 0.975)
    tab = pd.DataFrame(
        records, columns="name k rate hits precision changed gain loss delta".split()
    )
    tab["low"] = tab.delta - width
    tab["high"] = tab.delta + width
    daily["tail_500"] = old / np.where(m, m, np.nan)
    daily.to_csv(out / f"{p}_daily.csv", index=False)
    daily.groupby(daily.day.str[:4]).mean(numeric_only=True).to_csv(out / f"{p}_years.csv")
    tab.to_csv(out / f"{p}_summary.csv", index=False)
    log(
        p,
        "zero",
        sum(m == 0),
        "tail",
        daily.tail_500.mean(),
        tab[tab.k == 500].to_string(index=False),
    )


def run(batch, fn, variants, script):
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
        scripts=[src.sha(Path(f)) for f in (__file__, script, src.__file__)],
    )
    for p, f in refs.items():
        assert src.sha(f) == summary.loc[f.name, "sha256"]
        plan["inputs"][p] = [src.sha(f), src.sha(src.file(5518, p)), *src.audit(p)]
    (out / "plan.json").write_text(json.dumps(plan))
    for p, f in refs.items():
        freeze(p, out, names, fn, f)
    for p in refs:
        evaluate(p, out, names, batch)


if __name__ == "__main__":
    run(5713, carry, "carry reverse plain frequency h1 other", __file__)
