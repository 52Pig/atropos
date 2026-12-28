"""Frozen calendar contrasts. Run with src/backtest/recall_pipeline on PYTHONPATH."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from n13_path_replay import ROOT, PERIODS, sha, score, NAMES

SPARSE = sys.argv[1:] == ["5516"]
OUT = ROOT / ("independent500_5516" if SPARSE else "independent500_5515")
NAMES[:] = ["risk", "month", "quarter_half", "weekday", "third", "calendar"]


if SPARSE:
    NAMES[:] = ["risk", "all", "average", "reverse", "sparse"]


class Sparse:
    def __init__(self, n):
        self.totals = np.zeros((2, 5, 2, n))
        self.history = []

    def update(self, day, ids, hit, residual):
        assert len(hit)
        ratio = hit.mean()
        item = (day % 5, ids, residual / max(0.025, ratio), 2 if ratio < 0.1 else 1)
        self.history.append(item)
        self.adjust(item, 1)
        if len(self.history) > 252:
            self.adjust(self.history.pop(0), -1)

    def adjust(self, item, sign):
        phase, ids, delta, count = item
        for k in range(count):
            self.totals[k, phase, 0, ids] += sign * delta
            self.totals[k, phase, 1, ids] += sign

    def signals(self, ids):
        a, b = (self.totals[:, :, 0] / (10 + self.totals[:, :, 1]))[:, :, ids]
        sparse = np.median(b, axis=0)
        return 0.1 * np.clip([np.median(a, axis=0), b.mean(0), -sparse, sparse], -1, 1)


def read(f):
    return json.loads(f.read_text(encoding="utf-8-sig"))


def replay(data, days, status, sym, blocked):
    dates = pd.DatetimeIndex(days)
    keys = np.array(
        [
            dates.month - 1,
            (dates.month - 1) % 3 * 2 + (dates.day > 15),
            dates.weekday,
            np.minimum((dates.day - 1) // 10, 2),
        ]
    ).T
    memory = np.zeros((4, 12, 2, len(sym)))
    sparse = Sparse(len(sym))
    queue = []
    orders = np.full((len(days), len(NAMES), 500), -1, np.int32)
    close = data[:, :, 3] * data[:, :, 6]
    high = data[:, :, 1] * data[:, :, 6]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.diff(np.log(close), axis=0)
        amp = data[:, :, 1] / data[:, :, 2] - 1
    for i, day in enumerate(days):
        t = i + 61
        if i >= 6:
            ids, bins = queue.pop(0)
            start = high[t - 5, ids]
            end = close[t - 1, ids]
            good = (start > 0) & (end > 0) & np.isfinite(start + end)
            ids, bins = ids[good], bins[good]
            hit = (end[good] > 1.03 * start[good]).astype(float)
            residual = (
                hit - (np.bincount(bins, weights=hit) / np.maximum(1, np.bincount(bins)))[bins]
            )
            if SPARSE:
                sparse.update(i - 6, ids, hit, residual)
            for k, g in enumerate(keys[i - 6]):
                memory[k, g, 0, ids] += residual
                memory[k, g, 1, ids] += 1
        u = r[t - 20 : t]
        a = amp[t - 19 : t + 1]
        ok = (
            status[i]
            & ~blocked[i]
            & (data[t, :, 4] > 0)
            & (close[t] > 0)
            & np.isfinite(u + a).all(0)
            & (a >= 0).all(0)
        )
        ids = np.flatnonzero(ok)
        assert len(ids) >= 500
        w = r[t - 60 : t, ids]
        good = np.isfinite(w).all(0)
        long = np.full(len(ids), 0.5)
        if good.any():
            long[good] = rankdata(w[:, good].std(0)) / good.sum()
        short = [
            u[:, ids].std(0),
            np.sqrt(np.mean(np.minimum(u[:, ids], 0) ** 2, 0)),
            np.median(a[:, ids], axis=0),
        ]
        base = (long + sum(rankdata(x) / len(ids) for x in short)) / 4
        queue.append((ids, np.minimum(9, ((rankdata(base) - 1) * 10 / len(ids)).astype(int))))
        delta = np.array(
            [memory[k, g, 0, ids] / (20 + memory[k, g, 1, ids]) for k, g in enumerate(keys[i])]
        )
        variants = sparse.signals(ids) if SPARSE else [*delta, delta.mean(0)]
        for j, v in enumerate([base, *(base + np.asarray(variants))]):
            orders[i, j] = ids[np.lexsort((sym[ids], -v))[:500]]
        if i % 250 == 0:
            print(day, len(ids), time.ctime(), flush=True)
    return orders


def run():
    print(os.getpid(), sys.argv, time.ctime(), flush=True)
    OUT.mkdir()
    refs = read(ROOT / "independent500_5509/plan.json")["sources"]
    cfg = dict(
        inputs=refs,
        code=sha(Path(__file__)),
        evaluation=sha(Path(sys.modules["n13_path_replay"].__file__)),
        names=NAMES,
        primary=NAMES[-1],
        budget=[300, 400, 500],
        lag=6,
        prior=10 if SPARSE else 20,
        threshold=0.30,
        block=20,
    )
    (OUT / "plan.json").write_text(json.dumps(cfg, indent=2))
    for p, f in PERIODS.items():
        paths = [
            ROOT / f,
            ROOT / "independent500_5353" / f"{p}.npz",
            ROOT / "independent500_10" / p / "features.npz",
        ]
        assert list(map(sha, paths)) == refs[p]
        z, b, u = map(np.load, paths)
        data, days, status, sym = [z[k] for k in ("data", "days", "status", "symbols")]
        assert len(data) == len(days) + 61 and (days[1:] > days[:-1]).all()
        assert (
            np.array_equal(sym, u["sym"])
            and np.array_equal(days, b["days"])
            and np.array_equal(days, u["days"])
        )
        ranks = b["ranks"]
        assert ranks.shape == (len(days), 7, len(sym)) and ranks.max() <= 100
        blocked = ranks.any(1)
        orders = replay(data, days, status, sym, blocked)
        assert orders.min() >= 0 and (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
        assert not blocked[np.arange(len(days))[:, None, None], orders].any()
        n = 371
        data[61 + n :] = 0
        status[n:] = False
        blocked[n:] = True
        np.testing.assert_equal(orders[:n], replay(data, days[:n], status, sym, blocked))
        path = OUT / f"{p}.npz"
        np.savez(path, orders=orders, days=days, symbols=sym, blocked=ranks.any(1))
        path.with_suffix(".sha").write_text(sha(path))
    for p in PERIODS:
        h = ROOT / "independent500_10" / p / "history.npz"
        assert sha(h) == read(h.with_suffix(".json"))["digest"]
        score(OUT, p)
        ref = ROOT / "independent500_4310" / f"{p}.npz"
        assert sha(ref) == read(ref.with_suffix(".json"))[0]
        q = np.load(ref)
        v = np.load(OUT / f"{p}.npz")
        assert np.array_equal(v["days"], q["days"])
        ids = q["orders"][:, read(ref.parent / "plan.json")["names"].index("steadyTilt")]
        assert not v["blocked"][np.arange(len(ids))[:, None], ids].any()
        y = np.load(h)
        old = (y["label"][np.arange(len(ids))[:, None], ids] == 1).sum(1) / y["miss"]
        chosen = v["orders"][:, -1]
        target = y["label"] == 1
        audit = []
        for i, (new, old_ids) in enumerate(zip(chosen, ids)):
            new_only = np.setdiff1d(new, old_ids)
            old_only = np.setdiff1d(old_ids, new)
            assert len(new_only) == len(old_only)
            audit.append([len(new_only), target[i, new_only].sum(), target[i, old_only].sum()])
        pd.DataFrame(audit, index=v["days"], columns=["unique", "enter", "leave"]).to_csv(
            OUT / f"{p}_exchange.csv"
        )
        results = []
        take = (
            np.random.default_rng(5515).integers(len(ids), size=(2000, 61, 1)) + np.arange(20)
        ) % len(ids)
        take = take.reshape(2000, -1)[:, : len(ids)]
        for j in NAMES:
            a = pd.read_csv(OUT / f"{p}_{j}_500.csv")
            for name, c in [
                ("risk", pd.read_csv(OUT / f"{p}_risk_500.csv").rate.to_numpy()),
                ("4310", old),
            ]:
                d = a.rate.to_numpy() - c
                results.append(
                    [j, name, c.mean(), d.mean(), *np.quantile(d[take].mean(1), [0.025, 0.975])]
                )
        pd.DataFrame(
            results, columns=["name", "control", "reference", "difference", "low", "high"]
        ).to_csv(OUT / f"{p}_paired.csv", index=False)


if __name__ == "__main__":
    run()
