"""Historical N13 study, using only frozen ranks for replacement."""

from pathlib import Path
import hashlib
import json
import sys
import os
import time

import numpy as np
import pandas as pd

ROOT = Path("output/recall_pipeline/n13_current_7_route_2021_2025")
OUT = ROOT / "independent500_5517"
CAPS = [0, 10, 25, 50]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def exchange(base, risk, sparse, symbols):
    ranks = np.full((2, len(symbols)), 501, int)
    ranks[0, risk] = np.arange(1, 501)
    ranks[1, sparse] = np.arange(1, 501)
    gain = ranks[0] - ranks[1]
    entering = np.setdiff1d(sparse[:300], base)
    entering = entering[gain[entering] >= 100]
    entering = entering[np.lexsort((symbols[entering], ranks[1, entering], -gain[entering]))]
    eligible = np.flatnonzero(ranks[1, base] == 501)
    eligible = eligible[eligible >= 400]
    removed = eligible[np.lexsort((-eligible, -ranks[0, base[eligible]]))]
    outputs = []
    for cap in CAPS:
        n = min(len(entering), len(removed), cap)
        outputs.append(np.r_[np.delete(base, removed[:n]), entering[:n]])
    return outputs


def run():
    print(time.ctime(), os.getpid(), sys.argv, flush=True)
    OUT.mkdir()
    sources = {}
    for p in ("early", "recent"):
        a, b = [ROOT / f"independent500_{v}" / f"{p}.npz" for v in (4310, 5516)]
        assert sha(a) == read(a.with_suffix(".json"))[0]
        assert sha(b) == b.with_suffix(".sha").read_text()
        sources[p] = [sha(a), sha(b)]
    cfg = dict(
        inputs=sources, script=sha(Path(__file__)), primary=25, caps=CAPS, k=500, goal=0.3, block=20
    )
    (OUT / "plan.json").write_text(json.dumps(cfg, indent=2))
    for p in sources:
        a, b = [ROOT / f"independent500_{v}" / f"{p}.npz" for v in (4310, 5516)]
        assert [sha(a), sha(b)] == sources[p]
        left, right = np.load(a), np.load(b)
        base = left["orders"][:, read(a.parent / "plan.json")["names"].index("steadyTilt")]
        names = read(b.parent / "plan.json")["names"]
        days, syms, blocked, raw = [right[k] for k in ("days", "symbols", "blocked", "orders")]
        np.testing.assert_equal(days, left["days"])
        orders = np.array(
            [
                exchange(x, y[names.index("risk")], y[names.index("sparse")], syms)
                for x, y in zip(base, raw)
            ]
        )
        np.testing.assert_equal(base, orders[:, 0])
        assert orders.shape == (len(days), 4, 500) and orders.min() >= 0
        assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
        assert not blocked[np.arange(len(days))[:, None, None], orders].any()
        path = OUT / f"{p}.npz"
        np.savez(path, orders=orders, days=days, symbols=syms, blocked=blocked)
        path.with_suffix(".sha").write_text(sha(path))
        print("frozen", p, sha(path), time.ctime(), flush=True)
    results = []
    for p in sources:
        path = OUT / f"{p}.npz"
        assert sha(path) == path.with_suffix(".sha").read_text()
        z = np.load(path)
        days, orders = z["days"], z["orders"]
        h = ROOT / "independent500_10" / p / "history.npz"
        assert sha(h) == read(h.with_suffix(".json"))["digest"]
        y, m = [np.load(h)[k] for k in ("label", "miss")]
        assert (m > 0).all() and np.array_equal(m, (y == 1).sum(1))
        assert not ((y >= 0) & z["blocked"]).any()
        mask = np.zeros_like(y, bool)
        idx = np.arange(len(m))[:, None]
        mask[idx, orders[:, 0]] = True
        target = y == 1
        starts = np.random.default_rng(5517).integers(len(days), size=(2000, 61, 1))
        take = ((starts + np.arange(20)) % len(days)).reshape(2000, -1)[:, : len(days)]
        for j, cap in enumerate(CAPS):
            kept = np.zeros_like(mask)
            kept[idx, orders[:, j]] = True
            entering = kept & ~mask
            removed = mask & ~kept
            hits = (target & kept).sum(1)
            add = (target & entering).sum(1)
            lost = (target & removed).sum(1)
            delta = (add - lost) / m
            lo, hi = np.quantile(delta[take].mean(1), [0.025, 0.975])
            df = pd.DataFrame(
                dict(
                    day=days,
                    miss=m,
                    hits=hits,
                    rate=hits / m,
                    unique=entering.sum(1),
                    add=add,
                    lost=lost,
                    delta=delta,
                )
            )
            df.to_csv(OUT / f"{p}_{cap}.csv", index=False)
            results.append(
                dict(
                    period=p,
                    cap=cap,
                    rate=df.rate.mean(),
                    precision=hits.mean() / 500,
                    unique=df.unique.mean(),
                    add=add.mean(),
                    lost=lost.mean(),
                    delta=delta.mean(),
                    low=lo,
                    high=hi,
                )
            )
    report = pd.DataFrame(results)
    print(report.to_string(index=False))
    report.to_csv(OUT / "comparison.csv", index=False)


if __name__ == "__main__":
    run()
