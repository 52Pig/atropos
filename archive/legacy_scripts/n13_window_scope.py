"""Post-freeze overlap diagnostics only."""

import sys
import pandas as pd
import numpy as np
import n13_peer_partition as src
from n13_minute_phase import log

out = src.ROOT / "independent500_5546"
out.mkdir()
log(sys.argv)
for p in src.PERIODS:
    ref = src.file(4310, p)
    assert src.sha(ref) == src.read(ref.with_suffix(".json"))[0]
    a = np.load(ref)
    days = a["days"]
    base = a["orders"][:, src.read(ref.parent / "plan.json")["names"].index("steadyTilt")]
    full = [base]
    primary = [base]
    for k in [5537, 5538, 5542, 5544, 5545]:
        f = src.file(k, p)
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        z = np.load(f)
        np.testing.assert_equal(days, z["days"])
        o = z["orders"]
        primary.append(o[:, 1])
        for q in o.transpose(1, 0, 2):
            if not any(np.array_equal(q, b) for b in full):
                full.append(q)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    blocked = np.load(src.file(5353, p))["ranks"].any(1)
    for name, orders in [("primary", primary), ("full", full)]:
        rows = []
        for i, d in enumerate(days):
            lists = np.stack([x[i] for x in orders])
            assert lists.shape[1] == 500 and not blocked[i, lists].any()
            assert (np.diff(np.sort(lists, axis=1), axis=1) > 0).all()
            votes = np.bincount(lists.ravel(), minlength=y.shape[1])
            size = np.bincount(votes, minlength=len(orders) + 1)[::-1]
            hits = np.bincount(votes[y[i]], minlength=len(orders) + 1)[::-1]
            alloc = np.clip(500 - (np.cumsum(size) - size), 0, size)
            assert alloc.sum() == 500 and alloc[-1] == 0
            expected = (hits * alloc / np.maximum(1, size)).sum()
            union = hits[:-1].sum()
            denom = m[i] if m[i] else np.nan
            rows.append(
                [
                    d,
                    m[i],
                    size[:-1].sum(),
                    size[0],
                    union,
                    min(500, union) / denom,
                    expected / denom,
                    y[i, base[i]].sum() / denom,
                ]
            )
        df = pd.DataFrame(rows, columns="day miss union common targets ceiling vote base".split())
        df.to_csv(out / f"{p}_{name}.csv", index=False)
        log(p, name, len(orders), df.mean(numeric_only=True).to_dict())
