"""N13 periodic trading research. Freeze both periods before outcome access."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import n13_minute_phase as minute
import n13_phase_history as history
import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5537"
NAMES = [
    "risk",
    "phase_drift",
    "shift_drift",
    "phase",
    "negative",
    "contrast",
    "direction",
    "lag",
    "intensity",
    "drift",
    "emerge",
    "pure",
]


def rank(values):
    return pd.DataFrame(values).rank(pct=True, method="average").to_numpy() - 0.5


def average(x, required):
    n = np.isfinite(x).sum(0)
    return np.where(n >= required, np.nansum(x, axis=0) / np.maximum(n, 1), np.nan)


def scores(window):
    p, q, d, r, lag, intensity = average(window[-5:], 3).T
    before = average(window[:-5, :, 0], 9)
    raw = np.column_stack(
        [np.maximum(p, 0) * r, np.maximum(q, 0) * r, p, -p, p - q, d, lag, intensity, r, p - before]
    )
    raw[~np.isfinite(window[-1, :, 0])] = np.nan
    return rank(raw)


def replay(days, sym, v, x):
    orders = np.empty((len(days), len(NAMES), 500), np.int32)
    count = []
    for i, day in enumerate(days):
        ids = np.flatnonzero(v[i] > 0)
        base = v[i, ids]
        tick = sym[ids]
        signals = scores(x[max(0, i - 19) : i + 1, ids])
        available = np.isfinite(signals[:, 0])
        count.append(
            [
                day,
                len(ids),
                np.isfinite(x[i, ids, 0]).sum(),
                available.sum(),
                np.isfinite(signals[:, -1]).sum(),
            ]
        )

        def top(s):
            return ids[np.lexsort((tick, -base, -s))[:500]]

        orders[i, 0] = top(base)
        for j, term in enumerate(signals.T, 1):
            orders[i, j] = top(base + 0.2 * np.nan_to_num(term))
        orders[i, -1] = (
            top(np.where(available, signals[:, 0], -1)) if available.sum() >= 500 else orders[i, 0]
        )
        if i % 250 == 0:
            minute.log(day, i, len(days))
    return orders, pd.DataFrame(count, columns=["day", "pool", "minute", "usable", "emerge"])


def load_features(p, z, activation):
    v, days = z["vol"], z["days"]
    panel = np.full((*v.shape, 6), np.nan, dtype=np.float32)
    sources = {}
    for i, day in enumerate(days):
        d = day.replace("-", "")
        f = minute.OUT / f"{d}.npz"
        assert src.sha(f) == activation["cache"][d]
        with np.load(f) as a:
            assert a["day"].item() == d and a["total"].item() == (v[i] > 0).sum()
            ids = a["idx"]
            assert (v[i, ids] > 0).all() and len(np.unique(ids)) == len(ids)
            assert (ids >= 0).all() and (ids < v.shape[1]).all()
            data = a["out"]
            assert data.shape == (len(ids), 8) and np.isfinite(data).all()
            if len(ids):
                panel[i, ids] = rank(data[:, :6])
            sources[d] = a["sha"].item()
    (OUT / f"{p}_raw.json").write_text(json.dumps(sources))
    return panel


def freeze(p, activation, inputs):
    f = src.file(5518, p)
    assert src.sha(f) == inputs[0] == f.with_suffix(".sha").read_text()
    assert src.audit(p) == inputs[1:]
    z = np.load(f)
    days, sym, vol, blocked = [z[k] for k in ["days", "symbols", "vol", "blocked"]]
    np.testing.assert_equal(blocked, np.load(src.file(5353, p))["ranks"].any(1))
    panel = load_features(p, z, activation)
    orders, coverage = replay(days, sym, vol, panel)
    assert (orders >= 0).all() and (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    assert not blocked[np.arange(len(days))[:, None, None], orders].any()
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    history.freeze(p, z, days, sym, vol, blocked, panel)
    n = 125
    panel[n:] = 999
    volcopy = vol.copy()
    volcopy[n:] = 0
    np.testing.assert_equal(replay(days[:n], sym, volcopy, panel)[0], orders[:n])
    np.testing.assert_equal(replay(days[:n], sym, vol[:n], panel[:n])[0], orders[:n])
    coverage.to_csv(OUT / f"{p}_coverage.csv", index=False)
    target = OUT / f"{p}.npz"
    np.savez(
        target, days=days, orders=orders, symbols=sym, blocked=blocked, groups=z["groups"], vol=vol
    )
    target.with_suffix(".sha").write_text(src.sha(target))
    minute.log(p, "frozen", coverage.mean(numeric_only=True).to_dict())


def intervals():
    estimates = []
    draws = []
    rng = np.random.default_rng(5537)
    for p in src.PERIODS:
        df = pd.read_csv(OUT / f"{p}_daily.csv")
        diff = pd.DataFrame(
            {
                p + "_" + a + "_" + b: df[a + "_500"] - df[b + "_500" if b != "control" else b]
                for a, b in [
                    ("phase_drift", "shift_drift"),
                    ("phase_drift", "risk"),
                    ("contrast", "risk"),
                    ("phase", "negative"),
                    ("pure", "control"),
                ]
            }
        )
        x = diff.to_numpy()
        estimates.append(diff.mean())
        reps = []
        for _ in range(50):
            take = (rng.integers(len(x), size=(100, (len(x) + 19) // 20, 1)) + np.arange(20)) % len(
                x
            )
            reps.append(x[take.reshape(100, -1)[:, : len(x)]].mean(1))
        draws.append(np.vstack(reps))
    means = pd.concat(estimates)
    e = np.hstack(draws) - means.values
    se = e.std(0, ddof=1)
    q = np.quantile(np.abs(e / np.maximum(se, 1e-12)).max(1), 0.95)
    table = pd.DataFrame(dict(delta=means, low=means - q * se, high=means + q * se)) * 100
    table.to_csv(OUT / "paired_pp.csv")
    print(table.to_string(), flush=True)


def main():
    minute.log(os.getpid(), sys.argv, time.ctime())
    scan = src.read(minute.OUT / "plan.json")
    act = minute.OUT / "activation.json"
    activation = src.read(act)
    assert src.sha(minute.OUT / "plan.json") == activation["plan"]
    assert scan["script"] == src.sha(Path(minute.__file__)) and scan["names"] == minute.NAMES
    OUT.mkdir()
    cfg = dict(
        script=src.sha(Path(__file__)),
        activation=src.sha(act),
        diagnostics=src.sha(Path(diag.__file__)),
        parent=src.sha(Path(src.__file__)),
        inputs=scan["inputs"],
        names=NAMES,
        primary=NAMES[1],
        target=0.30,
        k=[300, 400, 500],
        seed=5537,
    )
    history.register(cfg)
    (OUT / "plan.json").write_text(json.dumps(cfg, indent=2))
    for p in src.PERIODS:
        freeze(p, activation, scan["inputs"][p])
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
        src.evaluate(p, history.OUT, history.NAMES)
        diag.changes(p, history.OUT, history.NAMES)
    intervals()


if __name__ == "__main__":
    main()
