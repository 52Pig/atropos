import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log
from n13_outside_swap import within

OUT = src.ROOT / "independent500_5613"
NAMES = ["lower", "ratio", "range", "upper"]


def signals(w):
    a = w[:, :, 1:4].astype(float) * w[:, :, 6, None]
    assert np.isfinite(a).all() and (a > 0).all() and len(a) == 21
    hi, lo, cl = a.transpose(2, 0, 1)
    low = np.log(cl[1:] / lo[1:])
    high = np.log(hi[1:] / cl[1:])
    span = low + high
    ratio = np.divide(low, span, out=np.full_like(span, 0.5), where=span > 0)
    return np.stack([np.median(t, 0) for t in [low, ratio, span, high]])


def freeze(p):
    f = src.file(5609, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    panel = np.load(src.ROOT / src.PERIODS[p])
    sym = panel["symbols"]
    np.testing.assert_equal(sym, z["symbols"])
    np.testing.assert_equal(panel["days"], z["days"])
    a = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        a[61:, bj["allcol"], :7] = bj["combined"]
    x = np.load(src.file(2124, p))["stats"]
    zero = (z["counts"] == 0) & (x[:, 0] > 0)
    assert not (zero & np.load(src.file(5353, p))["ranks"].any(1)).any()
    pairs = np.zeros((len(NAMES), *zero.shape), dtype=np.int8)
    for i, row in enumerate(zero):
        if i % 250 == 0:
            log(p, i)
        ids = np.flatnonzero(row)
        if not len(ids):
            continue
        v, pr, amt = x[i, :3][:, ids]
        g = ((np.ceil(v * 10) - 1) * 16 + (np.ceil(pr * 4) - 1) * 4 + np.ceil(amt * 4) - 1).astype(
            int
        )
        assert g.min() >= 0 and g.max() < 160
        feat = signals(a[41 + i : 62 + i, ids])
        spread = feat[2]
        ix = np.lexsort((sym[ids], spread, g))
        groups = g[ix]
        seq = within(groups)
        left = np.flatnonzero((seq % 2 == 0) & (seq + 1 < np.bincount(groups)[groups]))
        assert (groups[left] == groups[left + 1]).all()
        lft = ix[left]
        rgt = ix[left + 1]
        ok = (spread[lft] > 0) & (spread[rgt] <= spread[lft] * 1.05)
        for j, score in enumerate(feat):
            sign = np.sign(score[rgt] - score[lft])
            pairs[j, i, ids[lft[ok]]] = -sign[ok]
            pairs[j, i, ids[rgt[ok]]] = sign[ok]
    assert not pairs.sum(2).any()
    out = OUT / f"{p}.npz"
    np.savez(out, pairs=pairs, days=z["days"], total=zero.sum(1))
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen")


def check(p, rng):
    f = OUT / f"{p}.npz"
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0
    values = []
    rows = []
    for name, pair in zip(NAMES, z["pairs"], strict=True):
        num = (pair > 0).sum(1)
        high = ((pair > 0) & y).sum(1)
        low = ((pair < 0) & y).sum(1)
        delta = (high - low) / m
        values.append(delta)
        rows.append(
            [
                p,
                name,
                num.mean(),
                (num * 2 / z["total"]).mean(),
                high.sum() / num.sum(),
                low.sum() / num.sum(),
                delta.mean() * 100,
            ]
        )
        pd.DataFrame(dict(day=z["days"], num=num, high=high, low=low, delta=delta)).to_csv(
            OUT / f"{p}_{name}.csv", index=False
        )
    a = np.stack(values, axis=1)
    errors = []
    for _ in range(50):
        starts = rng.integers(len(m), size=(100, (len(m) + 19) // 20))
        idx = ((starts[:, :, None] + np.arange(20)) % len(m)).reshape(100, -1)[:, : len(m)]
        errors.extend(np.abs(a[idx].mean(1) - a.mean(0)).max(1))
    return rows, errors


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                script=src.sha(Path(__file__)),
                names=NAMES,
                inputs={p: src.audit(p) + [src.sha(src.file(5609, p))] for p in src.PERIODS},
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    rng = np.random.default_rng(5613)
    data = [check(p, rng) for p in src.PERIODS]
    width = np.quantile(np.max([err for _, err in data], 0), 0.95) * 100
    df = pd.DataFrame(
        [r for rows, _ in data for r in rows],
        columns="period feature pairs coverage high low pp".split(),
    )
    df["lower"] = df.pp - width
    df["upper"] = df.pp + width
    df.to_csv(OUT / "summary.csv", index=False)
    log(df.to_string(index=False))
