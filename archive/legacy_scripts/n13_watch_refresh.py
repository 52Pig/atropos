import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as s
from n13_minute_phase import log
from n13_separate_runs import inputs

OUT = s.ROOT / "independent500_5645"
KS = (5, 20, 60, 120, 240)


def make(dayvol, sym, w):
    ok = dayvol > 0
    win = ok & (w[4:, :, 3] * w[4:, :, 6] > 1.03 * w[:-4, :, 1] * w[:-4, :, 6])
    score = win / np.maximum(1, win.sum(1, keepdims=True))
    orders = np.full((len(ok), len(KS), 2, 500), -1, np.int32)
    for j, k in enumerate(KS):
        for i, v in enumerate(dayvol):
            if i % k == 0:
                old = score[max(0, i - k) : i].sum(0)
            ids = np.flatnonzero(ok[i])
            current = ids[np.lexsort((sym[ids], -v[ids], -old[ids]))[:500]]
            if i % k == 0:
                fixed = current.copy()
            orders[i, j, 0] = np.where(ok[i, fixed], fixed, -1)
            orders[i, j, 1] = current
    return orders


def freeze(p):
    z, *_ = inputs(p)
    data = np.load(s.ROOT / s.PERIODS[p])["data"]
    if p == "recent":
        bj = np.load(s.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    vol = z["vol"]
    sym = z["symbols"]
    w = data[57 : 61 + len(vol)].astype("float64")
    o = make(vol, sym, w)
    assert not (z["blocked"] & (vol > 0)).any()
    for part in o.transpose(1, 2, 0, 3).reshape(-1, len(vol), 500):
        assert (np.take_along_axis(vol, part, 1)[part >= 0] > 0).all()
        a = np.sort(part, axis=1)
        assert ((np.diff(a, axis=1) > 0) | (a[:, 1:] < 0)).all()
    f = OUT / f"{p}.npz"
    np.savez(f, orders=o, days=z["days"], vol=vol, symbols=sym)
    f.with_suffix(".sha").write_text(s.sha(f))
    w[604:] = 1
    v = vol[:601].copy()
    v[600] = np.where(v[600] > 0, 1.01 - v[600], 0)
    changed = make(v, sym, w[:605])
    np.testing.assert_equal(o[:600], changed[:600])
    assert (o[600] != changed[600]).any()
    log(p, "frozen and replayed")


def evaluate(p):
    f = OUT / f"{p}.npz"
    assert s.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    h = s.ROOT / "independent500_10" / p / "history.npz"
    assert s.sha(h) == s.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    assert m.min() > 0
    u = (y & (z["vol"] > 0)) / m[:, None]
    rows = []
    daily = pd.DataFrame(dict(day=z["days"], miss=m))
    for j, k in enumerate(KS):
        total = 0
        for i in range(0, len(m), k):
            a = u[i : i + k].sum(0)
            total += np.partition(a, -500)[-500:].sum()
        for mode, part in zip(
            ["fixed", "daily"], z["orders"][:, j].transpose(1, 0, 2), strict=True
        ):
            count = (part >= 0).sum(1)
            hits = (np.take_along_axis(y, part, 1) & (part >= 0)).sum(1)
            daily[f"{mode}{k}"] = hits / m
            if mode == "fixed":
                assert (hits / m).sum() <= total + 1e-8
            rows.append(
                [
                    k,
                    mode,
                    count.mean(),
                    hits.mean(),
                    hits.sum() / count.sum(),
                    (hits / m).mean(),
                    total / len(m) if mode == "fixed" else None,
                ]
            )
    df = pd.DataFrame(rows, columns="days mode size hits precision rate fixed_bound".split())
    df.to_csv(OUT / f"{p}.csv", index=False)
    daily.to_csv(OUT / f"{p}_daily.csv", index=False)
    log(p, df.to_string())


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                lengths=KS,
                script=s.sha(Path(__file__)),
                inputs={
                    p: s.audit(p) + [s.sha(s.file(k, p)) for k in (4310, 5568, 5589, 5222)]
                    for p in s.PERIODS
                },
            )
        )
    )
    for p in s.PERIODS:
        freeze(p)
    for p in s.PERIODS:
        evaluate(p)
