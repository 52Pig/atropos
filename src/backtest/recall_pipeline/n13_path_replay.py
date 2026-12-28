"""Independent 500-stock residual discovery. Only score() opens v2 labels."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("output/recall_pipeline/n13_current_7_route_2021_2025")
PERIODS = {"early": "discovery23/early.npz", "recent": "discovery06/panel.npz"}
NAMES = ["range", "path", "balanced", "blend"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(b, eligible):
    # b ends at signal close. Only ratios of adjusted prices enter the model.
    o, h, low_price, c, v, a, f, _ = b.transpose(2, 0, 1)
    p = c * f
    r = np.diff(np.log(p), axis=0)
    excess = r - np.nanmedian(r[:, eligible], axis=1, keepdims=True)
    cols = [c[-1], a[-1], (c[-1] - o[-1]) / o[-1], (h[-1] - c[-1]) / c[-1]]
    for w in (5, 20, 60):
        e = excess[-w:]
        u = r[-w:]
        cols.extend(
            [
                u.std(0),
                e.std(0),
                u.sum(0),
                e.sum(0),
                np.maximum(e, 0).sum(0),
                np.abs(e).mean(0),
                (h * f)[-w:].max(0) / p[-1],
                p[-1] / (low_price * f)[-w:].min(0),
                a[-1] / a[-w:].mean(0),
                (h[-w:] / low_price[-w:]).mean(0),
                (u * np.sign(e)).mean(0),
                np.abs(u).max(0),
            ]
        )
    x = np.stack(cols, axis=1)[eligible]
    x[~np.isfinite(x)] = np.nan
    return pd.DataFrame(x).rank(pct=True).to_numpy(dtype=np.float32)


def generate(z, blocked, period):
    data, status, days, sym = (z[k] for k in ("data", "status", "days", "symbols"))
    assert len(data) == len(days) + 61 and len(set(sym)) == len(sym)
    assert np.all(days[1:] > days[:-1])
    orders = np.full((len(days), len(NAMES), 500), -1, np.int32)
    history = []
    model = None
    for i, day in enumerate(days):
        b = data[i + 1 : i + 62]
        ok = status[i] & ~blocked[i] & (b[-1, :, 4] > 0) & (b[-1, :, 3] > 0)
        ids = np.flatnonzero(ok)
        x = features(b, ok)
        if i in (0, 600):
            altered = data[i + 1 : i + 65].copy()
            altered[61:] = -1000
            np.testing.assert_equal(features(altered[:61], ok), x)
        # Previous forecasts mature at T-1. Missing exits count as failures.
        if i >= 6:
            past, old = history[i - 6]
            high = data[i + 56, old, 1] * data[i + 56, old, 6]
            end = data[i + 60, old, 3] * data[i + 60, old, 6]
            y = (end > 1.03 * high) & (high > 0)
            history[i - 6] = (past, y.astype("f") / max(0.025, y.mean()))
        if i >= 126 and i % 126 == 0:
            from lightgbm import LGBMRegressor

            rows = history[max(0, i - 756) : i - 5 : 2]
            xx, yy = (np.concatenate(arr) for arr in zip(*rows))
            model = LGBMRegressor(
                n_jobs=3,
                n_estimators=70,
                num_leaves=15,
                min_child_samples=500,
                learning_rate=0.065,
                reg_lambda=20,
                verbosity=-1,
                random_state=5509,
            )
            model.fit(xx, yy)
        history.append((x[::4], ids[::4]))
        base = np.nan_to_num(x[:, [14, 15, 19, 23, 25, 29]], nan=0).mean(1)
        path = np.nan_to_num(x[:, [5, 8, 9, 15, 18, 19, 25, 28, 29]], nan=0).mean(1)
        pred = model.booster_.predict(x, num_threads=3) if model else path
        rank = pd.Series(pred).rank(pct=True).to_numpy()
        for j, val in enumerate((base, path, pred, rank + 0.4 * path)):
            top = ids[np.lexsort((sym[ids], -val))[:500]]
            assert len(set(top)) == len(top) and not blocked[i, top].any()
            orders[i, j, : len(top)] = top
        if i % 100 == 0:
            print(time.ctime(), period, day, len(ids), flush=True)
    return orders


def score(out, period):
    p = out / (period + ".npz")
    assert sha(p) == (out / (period + ".sha")).read_text()
    z = np.load(p)
    days, ranks = z["days"], z["orders"]
    h = ROOT / "independent500_10" / period / "history.npz"
    a = np.load(h)
    y, m = a["label"], a["miss"]
    assert np.array_equal((y == 1).sum(1), m)
    assert not ((y >= 0) & z["blocked"]).any()
    rows = []
    for j, name in enumerate(NAMES):
        for k in (300, 400, 500):
            ids = ranks[:, j, :k]
            n = (ids >= 0).sum(1)
            vals = np.where(ids >= 0, y[np.arange(len(m))[:, None], ids], -1)
            hits = (vals == 1).sum(1)
            q = hits / np.where(m > 0, m, np.nan)
            df = pd.DataFrame(
                dict(day=days, miss=m, size=n, hits=hits, valid=(vals >= 0).sum(1), rate=q)
            )
            df.to_csv(out / f"{period}_{name}_{k}.csv", index=False)
            rng = np.random.default_rng(5509)
            idx = (rng.integers(len(q), size=(2000, (len(q) + 19) // 20, 1)) + np.arange(20)) % len(
                q
            )
            idx = idx.reshape(2000, -1)[:, : len(q)]
            low, high = np.quantile(np.nanmean(q[idx], axis=1), [0.025, 0.975])
            rows.append(
                dict(
                    name=name,
                    k=k,
                    rate=np.nanmean(q),
                    low=low,
                    high=high,
                    empty_target=int((m == 0).sum()),
                    mean_hits=hits.mean(),
                    precision=hits.sum() / n.sum(),
                    invalid=(n - df.valid).mean(),
                    **df.groupby(df.day.str[:4]).rate.mean().to_dict(),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(out / (period + "_summary.csv"), index=False)
    print(table.round(5).to_string(index=False), sha(h), flush=True)


def main(out):
    print(os.getpid(), sys.argv, time.ctime(), flush=True)
    out.mkdir(exist_ok=False)
    plan = dict(
        code=sha(Path(__file__)),
        names=NAMES,
        primary="balanced",
        k=[300, 400, 500],
        train="historical price proxy T-6, no v2",
        target=0.30,
        block=20,
        sources={},
    )
    for period, panel in PERIODS.items():
        b = ROOT / "independent500_5353" / (period + ".npz")
        f = ROOT / "independent500_10" / period / "features.npz"
        meta = json.loads(b.with_suffix(".json").read_text())
        assert sha(b) == meta[0] and sha(f) == meta[2]
        plan["sources"][period] = [sha(ROOT / panel), sha(b), sha(f)]
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    for period, panel in PERIODS.items():
        b = np.load(ROOT / "independent500_5353" / (period + ".npz"))
        z = np.load(ROOT / panel)
        f = np.load(ROOT / "independent500_10" / period / "features.npz")
        assert np.array_equal(z["days"], b["days"]) and np.array_equal(z["symbols"], f["sym"])
        assert b["ranks"].shape[1] == 7 and b["ranks"].max() <= 100
        blocked = b["ranks"].any(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            orders = generate(z, blocked, period)
        p = out / (period + ".npz")
        np.savez(p, orders=orders, days=z["days"], symbols=z["symbols"], blocked=blocked)
        (out / (period + ".sha")).write_text(sha(p))
    for period in PERIODS:
        score(out, period)


if __name__ == "__main__":
    main(ROOT / sys.argv[1])
