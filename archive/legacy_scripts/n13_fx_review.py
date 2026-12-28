"""Recount frozen lists; paired block intervals and a whole-list ceiling."""

import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src

OUT = src.ROOT / "independent500_5535"


def checked(path):
    assert src.sha(path) == path.with_suffix(".sha").read_text()
    return np.load(path)


def recount(p):
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    hit = np.load(h)["label"] == 1
    m = hit.sum(1)
    np.testing.assert_equal(m, np.load(h)["miss"])
    assert (m > 0).all()
    paths = src.file(5353, p)
    assert src.sha(paths) == src.audit(p)[1]
    z = np.load(paths)
    blocked = z["ranks"].any(1)
    days = z["days"]
    assert not (blocked & hit).any()
    rows = np.arange(len(m))[:, None]
    ref = src.file(4310, p)
    assert src.sha(ref) == src.read(ref.with_suffix(".json"))[0]
    base = np.load(ref)["orders"][
        :, src.read(ref.parent / "plan.json")["names"].index("steadyTilt")
    ]
    table = pd.DataFrame(dict(day=days, control=hit[rows, base].sum(1) / m))
    for k, w in [(5532, 20), (5534, 140)]:
        f = src.file(k, p)
        frozen = checked(f)
        np.testing.assert_equal(frozen["days"], days)
        orders = frozen["orders"]
        assert orders.shape[-1] == 500 and orders.min() >= 0
        assert not blocked[rows[:, None, :], orders].any()
        assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
        assert (orders[:w] == orders[:w, :1]).all()
        old = pd.read_csv(f.parent / f"{p}_daily.csv")
        np.testing.assert_allclose(old.control, table.control)
        np.testing.assert_array_equal(old.day, days)
        for j, name in enumerate(src.read(f.parent / "plan.json")["names"]):
            rates = hit[rows, orders[:, j]].sum(1) / m
            np.testing.assert_allclose(rates, old[f"{name}_500"], atol=1e-13, rtol=0)
            table[f"r{k}_{name}"] = rates
    np.testing.assert_equal(table.r5532_risk.values, table.r5534_risk.values)
    best = table.drop(columns=["day"]).max(axis=1)
    print(p, "best all", best.mean(), "active", best.iloc[140:].mean(), flush=True)
    t = table.iloc[140:]
    t.groupby(t.day.str[:4]).mean(numeric_only=True).to_csv(OUT / f"{p}_annual.csv")
    return pd.DataFrame(
        {
            p + "_contrast_shift": t.r5534_contrast - t.r5534_shift,
            p + "_near_inverse": t.r5534_near - t.r5534_inverse,
            p + "_near_risk": t.r5534_near - t.r5534_risk,
            p + "_late_risk": t.r5532_late - t.r5532_risk,
        }
    )


if __name__ == "__main__":
    print(os.getpid(), sys.argv, time.ctime(), flush=True)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(dict(script=src.sha(Path(__file__)), seed=5535, length=20, n=5000, warm=140))
    )
    rng = np.random.default_rng(5535)
    samples = []
    raw = []
    for p in src.PERIODS:
        d = recount(p)
        raw.append(d.mean())
        x = d.to_numpy()
        blocks = []
        for _ in range(50):
            ix = (
                rng.integers(0, len(x), size=(100, (len(x) + 19) // 20, 1)) + np.arange(20)
            ) % len(x)
            blocks.append(x[ix.reshape(100, -1)[:, : len(x)]].mean(1))
        samples.append(np.vstack(blocks))
    point = pd.concat(raw)
    diffs = np.hstack(samples) - point.to_numpy()
    se = diffs.std(axis=0, ddof=1)
    q = np.quantile(np.max(np.abs(diffs / se), axis=1), 0.95)
    report = pd.DataFrame(dict(delta=point, lower=point - q * se, upper=point + q * se)) * 100
    report.to_csv(OUT / "paired_pp.csv")
    print(report.to_string())
