"""Retrospective upper bounds only, never create picks from observed rates."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5675"


def freeze(p):
    rng = np.random.default_rng(5675)
    files = [src.file(i, p) for i in range(5670, 5674)]
    hashes = [src.sha(f) for f in files]
    assert hashes == [f.with_suffix(".sha").read_text() for f in files]
    z = np.load(files[1])
    days = z["days"]
    v = z["vol"]
    tier = np.ceil(v * 10).astype(np.int8) - 1
    blocked = np.load(src.file(5353, p))["ranks"].any(1)
    assert not ((tier >= 0) & blocked).any()
    groups = {"risk": tier, "states": np.where(tier >= 0, 5 * tier + z["states"] + 1, -1)}
    votes = np.zeros_like(tier)
    for j in (0, 2, 3):
        a = np.load(files[j])
        for key in ["symbols", "days", "vol", "blocked"]:
            np.testing.assert_array_equal(z[key], a[key])
        chosen = a["orders"][:, 1]
        flag = np.zeros_like(tier)
        flag[np.arange(len(days))[:, None], chosen] = 1
        assert not flag[tier < 0].any() and (flag.sum(1) == 500).all()
        votes += flag
        groups[f"plus{5670 + j}"] = np.where(tier >= 0, 2 * tier + flag, -1)
    groups["votes"] = np.where(tier >= 0, 4 * tier + votes, -1)
    perm = votes.copy()
    for i in range(len(days)):
        for k in range(10):
            ids = np.flatnonzero(tier[i] == k)
            perm[i, ids] = rng.permutation(votes[i, ids])
    groups["shuffled"] = np.where(tier >= 0, 4 * tier + perm, -1)
    f = OUT / f"{p}.npz"
    np.savez(f, days=days, **groups)
    f.with_suffix(".json").write_text(json.dumps([src.sha(f), *hashes]))
    log(p, "frozen")


def ceiling(n, h, L):
    # Seat yield is constant until all positives within the group are recovered.
    cap = h + (n - h) / L
    rate = np.divide(h, cap, out=np.zeros_like(cap), where=cap > 0)
    idx = np.argsort(-rate, axis=1)
    c = np.take_along_axis(cap, idx, axis=1)
    q = np.take_along_axis(rate, idx, axis=1)
    picks = np.minimum(c, np.maximum(0, 500 - (np.cumsum(c, 1) - c)))
    assert np.all(picks.sum(1) <= 500 + 1e-7)
    return np.sum(q * picks, axis=1)


def run(p):
    f = OUT / f"{p}.npz"
    assert src.sha(f) == src.read(f.with_suffix(".json"))[0]
    a = np.load(f)
    hist = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(hist) == src.read(hist.with_suffix(".json"))["digest"]
    y = np.load(hist)["label"] == 1
    m = np.load(hist)["miss"]
    np.testing.assert_array_equal(y.sum(1), m)
    assert m.min() > 0
    daily = pd.DataFrame(dict(day=a["days"], miss=m))
    nday = len(m)
    rows = []
    ref = a["risk"] >= 0
    for key in a.files:
        if key == "days":
            continue
        group = a[key]
        np.testing.assert_array_equal(group >= 0, ref)
        width = int(group.max()) + 1
        ids = (group + np.arange(nday)[:, None] * width)[ref]

        def count(i):
            return np.bincount(i, minlength=width * nday).reshape(nday, width)

        n = count(ids)
        h = count(ids[y[ref]])
        assert np.all(h <= n)
        np.testing.assert_array_equal(h.sum(1), (ref & y).sum(1))
        if key == "risk":
            np.testing.assert_allclose(
                ceiling(n.sum(1, keepdims=True), h.sum(1, keepdims=True), 1),
                500 * h.sum(1) / n.sum(1),
            )

        def mean(ratio):
            return np.mean(ceiling(n, h, ratio) / m)

        levels = [1, 1.5, 2, 3]
        vals = []
        for ratio in levels:
            v = ceiling(n, h, ratio) / m
            daily[f"{key}_{ratio}"] = v
            vals.append(v.mean())
        assert np.all(np.diff(vals) >= -1e-10)
        lo, hi = 1.0, 128.0
        assert mean(hi) >= 0.3
        for _ in range(30):
            mid = (lo + hi) / 2
            if mean(mid) >= 0.3:
                hi = mid
            else:
                lo = mid
        rows.append([key, *vals, hi])
    df = pd.DataFrame(rows, columns="group uniform L1_5 L2 L3 needed".split())
    df.to_csv(OUT / f"{p}_summary.csv", index=False)
    daily.to_csv(OUT / f"{p}_daily.csv", index=False)
    log(p, df.to_string())


if __name__ == "__main__":
    OUT.mkdir()
    (OUT / "script.sha").write_text(src.sha(Path(__file__)))
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        run(p)
