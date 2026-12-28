"""N13 descriptive matched contrasts, separate from candidate evaluation."""

from pathlib import Path
import os
import time
import sys
import json
import numpy as np
import pandas as pd
from n13_peer_partition import ROOT, PERIODS, read, sha, file

OUT = ROOT / "independent500_5521"
LEVELS = ["raw", "risk", "price", "activity", "beta"]


def freeze(p, hashes):
    data, prior, ref = [file(k, p) for k in (5520, 2124, 4310)]
    assert hashes == list(map(sha, [data, prior, ref]))
    assert hashes[0] == data.with_suffix(".sha").read_text()
    for path in [prior, ref]:
        assert sha(path) == read(path.with_suffix(".json"))[0]
    z = np.load(data)
    days, sym, v, sig = [z[k] for k in ("days", "symbols", "vol", "signal")]
    base = np.load(ref)
    ctrl = base["orders"][:, read(ref.parent / "plan.json")["names"].index("steadyTilt")]
    factors = np.load(prior)
    x = factors["stats"]
    assert (
        np.array_equal(x[:, 0], v)
        and np.array_equal(days, factors["days"])
        and np.array_equal(days, base["days"])
    )
    mask = (np.ceil(v * 10) >= 6) & (np.ceil(v * 10) <= 9)
    mask[np.arange(len(days))[:, None], ctrl] = False
    pair = np.full((len(days), len(LEVELS), 2, mask.sum(1).max() // 5), -1, np.int32)
    for i in range(len(days)):
        ids = np.flatnonzero(mask[i])
        order = ids[np.lexsort((sym[ids], -sig[i, ids]))]
        n = len(ids) // 5
        assert n > 0
        low, high = order[:n], order[-n:][::-1]
        pair[i, 0, :, :n] = [high, low]
        cell = np.ceil(10 * v[i]).astype(int)
        for j, col in enumerate([None, 1, 2, 4], 1):
            if col is not None:
                cell = cell * 5 + np.ceil(x[i, col] * 5).astype(int) - 1
            cnt = np.minimum(
                np.bincount(cell[low], minlength=1500), np.bincount(cell[high], minlength=1500)
            )
            for side, idx in enumerate([high, low]):
                ids0 = idx[np.argsort(cell[idx], kind="stable")]
                label = cell[ids0]
                pos = np.arange(n) - np.searchsorted(label, label)
                kept = ids0[pos < cnt[label]]
                pair[i, j, side, : len(kept)] = kept
            k = cnt.sum()
            assert np.array_equal(*cell[pair[i, j, :, :k]])
            assert len(np.unique(pair[i, j, :, :k])) == 2 * k
        if i % 400 == 0:
            print(time.ctime(), p, i, flush=True)
    f = OUT / f"{p}.npz"
    np.savez(f, pair=pair, days=days, symbols=sym)
    f.with_suffix(".sha").write_text(sha(f))


def evaluate(p):
    f = OUT / f"{p}.npz"
    assert sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    pair, days = z["pair"], z["days"]
    h = ROOT / "independent500_10" / p / "history.npz"
    assert sha(h) == read(h.with_suffix(".json"))["digest"]
    y, m = [np.load(h)[k] for k in ("label", "miss")]
    assert np.array_equal((y == 1).sum(1), m)
    hit = ((y[np.arange(len(days))[:, None, None, None], pair] == 1) & (pair >= 0)).sum(-1)
    n = (pair[:, :, 0] >= 0).sum(-1)
    ix = (np.random.default_rng(5521).integers(len(m), size=(2000, 61, 1)) + np.arange(20)) % len(m)
    ix = ix.reshape(2000, -1)[:, : len(m)]
    summary = []
    for j, name in enumerate(LEVELS):
        k = n[:, j]
        a, b = hit[:, j].T
        df = pd.DataFrame(
            dict(
                day=days,
                size=k,
                coverage=k / n[:, 0],
                sync=a,
                other=b,
                precision=(a - b) / np.where(k > 0, k, np.nan),
                rate=(a - b) / np.where(m > 0, m, np.nan),
            )
        )
        df.to_csv(OUT / f"{p}_{name}.csv", index=False)
        df.groupby(df.day.str[:4]).mean(numeric_only=True).to_csv(OUT / f"{p}_{name}_annual.csv")
        row = [name, (k == 0).sum(), (m == 0).sum(), k.mean(), df.coverage.mean(), (a - b).mean()]
        for v in [df.precision, df.rate]:
            row.extend(
                [v.mean(), *np.quantile(np.nanmean(v.to_numpy()[ix], axis=1), [0.025, 0.975])]
            )
        summary.append(row)
    t = pd.DataFrame(
        summary,
        columns="controls no_pairs no_targets pairs coverage hits precision lo hi rate low high".split(),
    )
    t.to_csv(OUT / f"{p}_summary.csv", index=False)
    print(p, t.to_string(index=False), flush=True)


if __name__ == "__main__":
    print(time.ctime(), os.getpid(), sys.argv, flush=True)
    OUT.mkdir()
    inputs = {p: [sha(file(k, p)) for k in [5520, 2124, 4310]] for p in PERIODS}
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                inputs=inputs,
                script=sha(Path(__file__)),
                levels=LEVELS,
                seed=5521,
                block=20,
                diagnostic=True,
            )
        )
    )
    for p in PERIODS:
        freeze(p, inputs[p])
    for p in PERIODS:
        evaluate(p)
