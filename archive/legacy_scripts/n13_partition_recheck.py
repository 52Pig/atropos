import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_silent_path import grouping

import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5682"
NAMES = "risk migration inverse separation change short pure".split()


def inputs(p):
    files = {k: src.file(k, p) for k in (4310, 5568, 5589, 5222, 5353, 2124)}
    for k in (4310, 5222, 5568, 5589):
        f = files[k]
        assert src.sha(f) == (
            src.read(f.with_suffix(".json"))[0]
            if k in (4310, 5222)
            else f.with_suffix(".sha").read_text()
        )
    a = {k: np.load(f) for k, f in files.items()}
    z = a[5568]
    for t in a.values():
        np.testing.assert_equal(t["days"], z["days"])
        if "symbols" in t:
            np.testing.assert_equal(t["symbols"], z["symbols"])
    x = a[2124]["stats"]
    h = a[5222]["ranks"].astype(np.int32)
    r = a[5353]["ranks"]
    np.testing.assert_equal(np.where((h > 0) & (h <= 100), h, 0), r[:, 6])
    np.testing.assert_equal(z["blocked"], r.any(1))
    np.testing.assert_equal(z["vol"], x[:, 0])
    g = a[5589]["g"]
    np.testing.assert_equal(g, np.where(x[:, 0] > 0, grouping(x, h), -1))
    base = a[4310]["orders"][
        :, src.read(files[4310].parent / "plan.json")["names"].index("steadyTilt")
    ]
    assert (np.take_along_axis(g, base, axis=1) >= 0).all()
    return z, x, h, g, base


def pick(x, sym, w, counts=None):
    ids = np.flatnonzero(x[0] > 0)
    a = w[:, ids, :7].astype(float)
    assert len(a) == 21 and np.isfinite(a).all() and (a > 0).all()
    v = x[0, ids]
    xlog = np.log(a[:-1, :, 1:4].mean(2) * a[:-1, :, 6])
    xlog -= xlog.mean(0)
    z = np.sort(xlog, axis=0)
    k = np.arange(4, 17)[:, None]
    left = np.cumsum(z, axis=0)[3:16]
    between = left**2 * 20 / (k * (20 - k))
    col = np.arange(len(ids))
    old = between.argmax(0) + 4
    valid = z[3:16] < z[4:17]
    has = valid.any(0)
    if counts is not None:
        counts.append((len(ids), int((z[old - 1, col] == z[old, col]).sum()), int((~has).sum())))
    between = np.where(valid, between, -1)
    cut = between.argmax(0) + 4
    sep = between.max(0) / np.maximum(1e-12, (xlog * xlog).sum(0))
    sep[~has] = 0
    assert (sep <= 1.00001).all()
    above = (xlog >= z[cut, col]) & has
    np.testing.assert_array_equal(above.sum(0)[has], 20 - cut[has])
    fast = above[-5:].mean(0)
    change = fast - above[:-5].mean(0)
    main = change * sep
    signals = [main, -main, sep, change, sep * (fast - above[-10:-5].mean(0)), main]
    scores = pd.DataFrame(np.stack(signals, 1)).rank(pct=True).to_numpy().T
    scores = v + 0.25 * scores
    scores[-1] = main
    return np.stack([ids[np.lexsort((sym[ids], -v, -score))[:500]] for score in scores])


def freeze(p):
    z, x, h, g, base = inputs(p)
    sym = z["symbols"]
    panel = np.load(src.ROOT / src.PERIODS[p])
    np.testing.assert_equal(panel["days"], z["days"])
    np.testing.assert_equal(panel["symbols"], sym)
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    orders = np.empty((len(g), len(NAMES), 500), dtype=np.int32)
    orders[:, 0] = z["orders"][:, 0]

    counts = []
    for i in range(len(g)):
        if i % 200 == 0:
            log(p, i)
        orders[i, 1:] = pick(x[i], sym, data[41 + i : 62 + i], counts)
        if i in (0, 250, 650, 900):
            np.testing.assert_equal(orders[i, 1:], pick(x[: i + 1][-1], sym, data[: 62 + i][-21:]))
    assert not z["blocked"][np.arange(len(g))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    prior = src.file(5680, p)
    assert src.sha(prior) == prior.with_suffix(".sha").read_text()
    before = np.load(prior)["orders"][: len(orders)]
    df = pd.DataFrame(counts, columns=["eligible", "split", "constant"])
    df["changed_slots"] = (before[:, 1] != orders[:, 1]).sum(1)
    df["changed_sets"] = (np.sort(before[:, 1], axis=1) != np.sort(orders[:, 1], axis=1)).any(1)
    log(p, df.sum().to_dict())
    if len(orders) == len(np.load(prior)["orders"]):
        frozen = src.file(5681, p)
        assert src.sha(frozen) == frozen.with_suffix(".sha").read_text()
        np.testing.assert_array_equal(np.load(frozen)["orders"], orders)
        df.to_csv(OUT / f"{p}_ties.csv", index=False)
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
                primary="migration",
                script=src.sha(Path(__file__)),
                inputs={
                    p: src.audit(p) + [src.sha(src.file(k, p)) for k in (4310, 5568, 5589, 5222)]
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
        log(p, tab[["days", "control", "migration_500"]].to_string())

    import n13_run_audit as qa

    qa.SCRIPTS = {5682: Path(__file__).name}
    qa.OUT = OUT / "audit"
    qa.OUT.mkdir()
    for p in src.PERIODS:
        qa.verify(p)
