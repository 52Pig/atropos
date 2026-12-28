import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5602"


def estimate(n, h, m, actual, k):
    cap = np.minimum(h, k)
    low = np.maximum(0, k - (n - h))
    assert ((low <= actual) & (actual <= cap)).all()
    count = low.sum()
    target = 0.30 * len(m)
    gap = target - (low / m).sum()
    for j in np.argsort(m):
        if gap <= 1e-10:
            break
        add = min(cap[j] - low[j], np.ceil(gap * m[j] - 1e-9))
        count += add
        gap -= add / m[j]
        if gap <= 1e-10:
            assert gap + 1 / m[j] > 0
    if gap > 1e-10:
        count = np.nan
    left, right = 0.0, float(k)
    for _ in range(60):
        mid = (left + right) / 2
        if (np.minimum(actual * mid, cap) / m).mean() < 0.30:
            left = mid
        else:
            right = mid
    scaled = np.minimum(actual * right, cap)
    if (scaled / m).mean() < 0.30 - 1e-10:
        right = np.nan
        scaled = scaled.astype(float) * np.nan
    return [
        len(m),
        (actual / m).mean(),
        actual.mean() / k,
        count / len(m) / k,
        right,
        scaled.mean() / k,
    ]


def audit(p):
    f = src.file(4310, p)
    assert src.sha(f) == src.read(f.with_suffix(".json"))[0]
    return src.audit(p) + [src.sha(f)]


def check(p):
    f = src.file(4310, p)
    z = np.load(f)
    base = z["orders"][:, src.read(f.parent / "plan.json")["names"].index("steadyTilt")]
    ok = np.load(src.file(2124, p))["stats"][:, 0] > 0
    assert np.take_along_axis(ok, base, axis=1).all()
    np.testing.assert_equal(z["days"], np.load(src.file(2124, p))["days"])
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"].astype(np.int64)
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0
    years = np.array([d[:4] for d in z["days"]])
    rows = []
    for k in [300, 400, 500]:
        actual = np.take_along_axis(y, base[:, :k], axis=1).sum(1)
        for yr in ["all", *np.unique(years)]:
            ix = (years == yr) | (yr == "all")
            rows.append(
                [yr, k, *estimate(ok[ix].sum(1), (ok[ix] & y[ix]).sum(1), m[ix], actual[ix], k)]
            )
    df = pd.DataFrame(rows, columns="year k days recall precision floor multiplier scaled".split())
    df.to_csv(OUT / f"{p}.csv", index=False)
    log(p, df.to_string(index=False))


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                script=src.sha(Path(__file__)),
                diagnostic_only=True,
                inputs={p: audit(p) for p in src.PERIODS},
            )
        )
    )
    for p in src.PERIODS:
        check(p)
