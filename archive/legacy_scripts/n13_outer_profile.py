"""Retrospective description only, no selection."""

import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log
import sys

out = src.ROOT / "independent500_5547"
out.mkdir()
log(sys.argv)
for p in src.PERIODS:
    f = src.file(4310, p)
    assert src.sha(f) == src.read(f.with_suffix(".json"))[0]
    a = np.load(f)
    days = a["days"]
    orders = [a["orders"][:, src.read(f.parent / "plan.json")["names"].index("steadyTilt")]]
    for k in [5537, 5538, 5542, 5544, 5545, 5518]:
        f = src.file(k, p)
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        z = np.load(f)
        np.testing.assert_equal(days, z["days"])
        if k != 5518:
            orders.append(z["orders"][:, 1])
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    v, g = z["vol"], z["groups"]
    blocked = np.load(src.file(5353, p))["ranks"].any(1)
    assert not ((v > 0) & blocked).any() and not (blocked & y).any()
    rows = []
    chk = pd.read_csv(src.file(5546, p).parent / f"{p}_primary.csv")
    for i, d in enumerate(days):
        ids = np.flatnonzero(v[i] > 0)
        mask = np.zeros(len(g[i]), bool)
        mask[np.concatenate([a[i] for a in orders])] = True
        assert (v[i, mask] > 0).all() and (y[i] & mask).sum() == chk.targets[i]
        group = g[i, ids]
        n = np.bincount(group)[group] - 1
        own = y[i, ids]
        other = np.bincount(group, weights=own)[group] - own
        rate = other / np.maximum(n, 1)
        ref = (own.sum() - own) / (len(ids) - 1)
        cat = np.select(
            [(group == 128) | (n < 4), other == 0, rate < ref, rate <= 2 * ref],
            [4, 0, 1, 2],
            default=3,
        )
        bucket = np.full(len(g[i]), 21)
        bucket[ids] = (np.ceil(v[i, ids] * 4).astype(int) - 1) * 5 + cat
        bucket[mask] = 20
        total = np.bincount(bucket, minlength=22)
        hits = np.bincount(bucket[y[i]], minlength=22)
        assert hits.sum() == m[i]
        for j in range(22):
            rows.append((d, j // 5, j % 5, total[j], hits[j], hits[j] / m[i] if m[i] else np.nan))
    df = pd.DataFrame(rows, columns="day quartile peer count hits share".split())
    df.to_csv(out / f"{p}.csv", index=False)
    for key, table in [("quartile", df), ("peer", df[df.quartile < 4])]:
        r = table.groupby(["day", key])[["count", "hits", "share"]].sum().groupby(key).mean()
        r["precision"] = r.hits / r["count"]
        r.to_csv(out / f"{p}_{key}.csv")
        log(p, key, r)
