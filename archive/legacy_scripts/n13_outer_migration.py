"""Matched feature diagnostics for the three-list complement."""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as s
from n13_separate_runs import inputs
from n13_minute_phase import log

OUT = s.ROOT / "independent500_5650"
FIELDS = "vol price activity ret beta gap position".split()
NAMES = [f"{k}_{name}" for k in ("five", "twenty", "accel") for name in FIELDS]


def score(x, i, ix, g):
    out = np.full((21, len(ix)), np.nan, np.float32)
    for block, lag in enumerate((5, 20, 20)):
        if i < lag:
            continue
        valid = x[i - lag, 0, ix] > 0
        if block == 2:
            valid &= x[i - 5, 0, ix] > 0
        ids = ix[valid]
        if not len(ids):
            continue
        delta = x[i][:, ids] - x[i - lag][:, ids]
        if block == 2:
            delta = (4 * (x[i][:, ids] - x[i - 5][:, ids]) - delta) / 3
        frame = pd.DataFrame(delta.T)
        group = g[valid]
        size = np.bincount(group, minlength=90)[group]
        q = (frame.groupby(group).rank().to_numpy() - 0.5) / size[:, None] - 0.5
        q[size < 5] = np.nan
        out[7 * block : 7 * block + 7, valid] = q.T
    return out


def freeze(p):
    z, x, _, _, base = inputs(p)
    ok = x[:, 0] > 0
    assert not (ok & z["blocked"]).any()
    assert np.all((x.transpose(0, 2, 1)[ok] > 0) & (x.transpose(0, 2, 1)[ok] <= 1))
    rows = np.arange(len(x))[:, None]
    ok[rows, base] = False
    for k, name in [(5646, "joint"), (5647, "near")]:
        f = s.file(k, p)
        assert s.sha(f) == f.with_suffix(".sha").read_text()
        a = np.load(f)
        np.testing.assert_equal(z["days"], a["days"])
        np.testing.assert_equal(z["symbols"], a["symbols"])
        ok[rows, a["orders"][:, s.read(f.parent / "plan.json")["names"].index(name)]] = False
    group = np.ceil(x[:, :3] * np.array([10, 3, 3])[None, :, None]).astype(int) - 1
    g = np.where(ok, group[:, 0] * 9 + group[:, 1] * 3 + group[:, 2], -1)
    result = np.full((len(x), 21, ok.shape[1]), np.nan, np.float32)
    for i in range(len(x)):
        if i % 250 == 0:
            log(p, i)
        ix = np.flatnonzero(ok[i])
        result[i][:, ix] = score(x, i, ix, g[i, ix])
    x[600:] = 0.5
    for i in range(601):
        ix = np.flatnonzero(ok[i])
        replay = score(x[: i + 1], i, ix, g[i, ix])
        if i < 600:
            np.testing.assert_equal(replay, result[i][:, ix])
        else:
            assert np.nanmax(abs(replay - result[i][:, ix])) > 0
    f = OUT / f"{p}.npz"
    np.savez(f, q=result, g=g, days=z["days"])
    f.with_suffix(".sha").write_text(s.sha(f))
    log(p, "frozen")


def evaluate(p):
    f = OUT / f"{p}.npz"
    assert s.sha(f) == f.with_suffix(".sha").read_text()
    a = np.load(f)
    q, g, days = a["q"], a["g"], a["days"]
    h = s.ROOT / "independent500_10" / p / "history.npz"
    assert s.sha(h) == s.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    denom = (y & (g >= 0)).sum(1)
    assert denom.min() > 0
    daily = np.full((len(y), 21), np.nan)
    coverage = np.zeros_like(daily)
    for i in range(len(y)):
        valid = np.isfinite(q[i])
        j, ix = np.where(valid)
        code = 90 * j + g[i, ix]
        label = y[i, ix]
        n = np.bincount(code, minlength=1890)
        pos = np.bincount(code, weights=label, minlength=1890)
        neg = n - pos
        delta = (
            np.bincount(code, weights=q[i, j, ix] * label, minlength=1890) * n / np.maximum(neg, 1)
        )
        delta[neg == 0] = 0
        counts = np.where(neg > 0, pos, 0).reshape(21, 90).sum(1)
        daily[i] = delta.reshape(21, 90).sum(1) / np.where(counts > 0, counts, np.nan)
        coverage[i] = counts / denom[i]
    assert np.nanmax(abs(daily)) <= 0.501
    df = pd.DataFrame(daily, columns=NAMES, index=days)
    df.to_csv(OUT / f"{p}_daily.csv")
    annual = df.groupby(df.index.str[:4]).mean()
    annual.to_csv(OUT / f"{p}_annual.csv")
    return daily, coverage.mean(0), annual


def main():
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                script=s.sha(Path(__file__)),
                names=NAMES,
                inputs={
                    p: s.audit(p)
                    + [s.sha(s.file(k, p)) for k in (4310, 5568, 5589, 5222, 5646, 5647)]
                    for p in s.PERIODS
                },
            )
        )
    )
    for p in s.PERIODS:
        freeze(p)
    rng = np.random.default_rng(5650)
    samples = []
    tables = []
    for p in s.PERIODS:
        d, c, a = evaluate(p)
        est = np.nanmean(d, axis=0)
        tables.append(
            pd.DataFrame(
                dict(
                    period=p,
                    signal=NAMES,
                    diff=est,
                    coverage=c,
                    positive=(a > 0).sum().to_numpy(),
                    days=np.isfinite(d).sum(0),
                )
            )
        )
        draw = (rng.integers(len(d), size=(2000, 61, 1)) + np.arange(20)) % len(d)
        w = np.stack(
            [np.bincount(t, minlength=len(d)) for t in draw.reshape(2000, -1)[:, : len(d)]]
        ).astype(float)
        samples.append(w @ np.nan_to_num(d) / (w @ np.isfinite(d)) - est)
    diff = np.column_stack(samples)
    std = diff.std(0)
    radius = std * np.quantile(np.max(abs(diff / std), axis=1), 0.95)
    tab = pd.concat(tables, ignore_index=True)
    tab["lo"] = tab["diff"] - radius
    tab["hi"] = tab["diff"] + radius
    tab.to_csv(OUT / "summary.csv", index=False)
    log(tab[(tab.lo > 0) | (tab.hi < 0)].to_string())


if __name__ == "__main__":
    log(sys.argv)
    main()
