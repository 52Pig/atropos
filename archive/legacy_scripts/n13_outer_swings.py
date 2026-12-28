import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_silent_path import grouping

import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5649"
NAMES = "risk repeat best average inverse outside pure".split()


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


def pick(x, sym, w, base, union):
    ids = np.flatnonzero(x[0] > 0)
    a = w[:, ids, :7].astype(float)
    assert len(a) == 21 and np.isfinite(a).all() and (a > 0).all()
    v = x[0, ids]
    close = (a[:, :, 3] * a[:, :, 6])[1:].reshape(4, 5, -1)
    high = (a[:, :, 1] * a[:, :, 6])[1:].reshape(4, 5, -1)
    low = np.minimum.accumulate(close[:, :-1], axis=1)
    gain = np.log(close[:, 1:] / low).max(1) - np.log(high[:, 0] / close[:, 0])
    main = np.sort(gain, axis=0)[1]
    signals = [main, gain.max(0), gain.mean(0), -main, main, main]
    scores = pd.DataFrame(np.stack(signals, 1)).rank(pct=True).to_numpy().T
    scores = v + 0.25 * scores
    scores[-2] = v
    scores[-1] = main
    outside = ~np.isin(ids, union)
    result = []
    for j, score in enumerate(scores):
        k = 500 if j == 5 else 100
        first = base[: 500 - k]
        keep = np.lexsort((sym[ids[outside]], -v[outside], -score[outside]))[:k]
        order = np.r_[first, ids[outside][keep], base[500 - k : 500 - len(keep)]]
        assert len(order) == 500
        result.append(order)
    return np.stack(result)


def extra(p):
    return [src.sha(src.file(k, p)) for k in (5646, 5647)]


def freeze(p):
    z, x, h, g, base = inputs(p)
    sources = []
    for k, name in [(5646, "joint"), (5647, "near")]:
        f = src.file(k, p)
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        a = np.load(f)
        np.testing.assert_equal(z["days"], a["days"][: len(g)])
        np.testing.assert_equal(z["symbols"], a["symbols"])
        idx = src.read(f.parent / "plan.json")["names"].index(name)
        sources.append(a["orders"][: len(g), idx])
    union = np.column_stack([base[: len(g)], *sources])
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

    for i in range(len(g)):
        if i % 200 == 0:
            log(p, i)
        orders[i, 1:] = pick(x[i], sym, data[41 + i : 62 + i], base[i], union[i])
        if i in (0, 250, 650, 900):
            np.testing.assert_equal(
                orders[i, 1:], pick(x[: i + 1][-1], sym, data[: 62 + i][-21:], base[i], union[i])
            )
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
                primary="repeat",
                exclusion_inputs={p: extra(p) for p in src.PERIODS},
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
        log(p, tab[["days", "control", "repeat_500"]].to_string())

    import n13_run_audit as qa

    qa.SCRIPTS = {5649: Path(__file__).name}
    qa.OUT = OUT / "audit"
    qa.OUT.mkdir()
    for p in src.PERIODS:
        qa.verify(p)
