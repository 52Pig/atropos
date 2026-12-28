"""Cross-sectional recurrence with disjoint query and retrieval universes."""

# ruff: noqa: E402 -- configure BLAS before importing NumPy
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_separate_runs import inputs
import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5653"
NAMES = "risk similar distant recent contrast reverse pure".split()


def disjoint(order):
    accepted = []
    for j in order:
        if all(abs(j - k) >= 5 for k in accepted):
            accepted.append(j)
            if len(accepted) == 10:
                break
    return accepted


def run(v, sym, data):
    n = len(v)
    assert len(data) == n + 61
    halves = [np.flatnonzero(sym.astype(int) % 2 == k) for k in (0, 1)]
    vec = [np.zeros((n, 2 * len(ids)), np.float32) for ids in halves]
    residual = np.zeros_like(v, dtype=float)
    seen = np.zeros_like(v, dtype=bool)
    orders = np.empty((n, len(NAMES), 500), np.int32)
    chosen = np.full((n, 2, 3, 10), -1, np.int16)
    for i in range(n):
        if i % 300 == 0:
            log("replay", n, i)
        end = 61 + i
        for k, ix in enumerate(halves):
            keep = v[i, ix] > 0
            ids = ix[keep]
            a = data[end - 5 : end + 1, ids, :7].astype(float)
            assert np.isfinite(a).all() and (a > 0).all()
            ret = np.log((a[-1, :, 3] * a[-1, :, 6]) / (a[-2, :, 3] * a[-2, :, 6]))
            flow = np.log(a[-1, :, 5] / a[0, :, 5])
            for h, (x, lim) in enumerate(((ret, 0.1), (flow, 2))):
                raw = np.clip(x - np.median(x), -lim, lim)
                vec[k][i].reshape(2, -1)[h, keep] = raw / max(1e-12, np.linalg.norm(raw))
            if i >= 6:
                j = i - 6
                b = data[end - 5 : end, ix, :7].astype(float)
                valid = (v[j, ix] > 0) & np.isfinite(b).all((0, 2)) & (b > 0).all((0, 2))
                who = ix[valid]
                b = b[:, valid]
                proxy = b[-1, :, 3] * b[-1, :, 6] > 1.03 * b[0, :, 1] * b[0, :, 6]
                band = np.ceil(10 * v[j, who]).astype(int) - 1
                avg = np.bincount(band, weights=proxy) / np.maximum(1, np.bincount(band))
                residual[j, who] = proxy - avg[band]
                seen[j, who] = True
        ids = np.flatnonzero(v[i] > 0)
        vol = v[i, ids]
        risk = ids[np.lexsort((sym[ids], -vol))[:500]]
        orders[i] = risk
        if i < 65:
            continue
        hist = np.arange(max(0, i - 130), i - 5)
        scores = np.zeros((3, len(sym)))
        for k, ix in enumerate(halves):
            query = vec[1 - k]
            similarity = query[hist] @ query[i] / 2
            selections = [
                hist[np.lexsort((-hist, -similarity))],
                hist[np.lexsort((-hist, similarity))],
                hist[::-1],
            ]
            for h, seq in enumerate(selections):
                chosen_days = disjoint(seq)
                if len(chosen_days) < 10:
                    continue
                chosen[i, k, h] = chosen_days
                rows = np.ix_(chosen_days, ix)
                scores[h, ix] = residual[rows].sum(0) / (5 + seen[rows].sum(0))
        if chosen[i].min() < 0:
            continue
        near, far, last = scores[:, ids]
        signals = [near, far, last, near - far, -near, near]
        pct = pd.DataFrame(np.stack(signals, 1)).rank(pct=True).to_numpy().T
        values = vol + 0.2 * pct
        values[-1] = near
        for slot, score in enumerate(values, 1):
            orders[i, slot] = ids[np.lexsort((sym[ids], -vol, -score))[:500]]
    return orders, chosen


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
    v = z["vol"]
    orders, chosen = run(v, sym, data)
    o, c = run(v[:600], sym, data[:661])
    np.testing.assert_equal(orders[:600], o)
    np.testing.assert_equal(chosen[:600], c)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert (v[np.arange(len(g))[:, None, None], orders] > 0).all()
    active = (chosen >= 0).all((1, 2, 3))
    assert (chosen[active].max((1, 2, 3)) <= np.flatnonzero(active) - 6).all()
    assert (np.diff(np.sort(chosen[active], axis=-1), axis=-1) >= 5).all()
    log(p, "active", active.sum())
    assert not z["blocked"][np.arange(len(g))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    out = OUT / f"{p}.npz"
    np.savez(
        out,
        orders=orders,
        chosen=chosen,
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
                primary="similar",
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
        log(p, tab[["days", "control", "similar_500"]].to_string())
