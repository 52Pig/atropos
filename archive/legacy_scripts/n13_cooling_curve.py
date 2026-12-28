"""Compare matched hit probabilities by age of a historical price move."""

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import n13_peer_partition as s
from n13_minute_phase import log
from n13_separate_runs import inputs

OUT = s.ROOT / "independent500_5655"
LAGS = [0, 1, 2, 3, 4, 5, 7, 10, 15]


def segments(x, base, data):
    ok = x[:, 0] > 0
    membership = np.zeros_like(ok)
    membership[np.arange(len(base))[:, None], base] = True
    band = np.ceil(x[:, 0] * 10).astype(int) - 1
    act = np.ceil(x[:, 2] * 3).astype(int) - 1
    group = np.where(ok, (band * 3 + act) * 2 + membership, -1).astype(np.int8)
    assert (group[ok] >= 0).all() and group.max() < 60
    result = np.full((len(LAGS), *ok.shape), -1, np.int8)
    for offset, j in enumerate(LAGS):
        first = data[57 - j : 57 - j + len(x)]
        last = data[61 - j : 61 - j + len(x)]
        start = first[:, :, 1][ok].astype(float) * first[:, :, 6][ok]
        end = last[:, :, 3][ok].astype(float) * last[:, :, 6][ok]
        assert (start > 0).all() and (end > 0).all() and np.isfinite(start + end).all()
        result[offset][ok] = sum(
            (end > k * start).astype(np.int8) for k in (1.02, 1.03, 1.04, 1.06)
        )
    return group, result


def freeze(p):
    z, x, _, _, base = inputs(p)
    a = np.load(s.ROOT / s.PERIODS[p])
    for key in ("days", "symbols"):
        np.testing.assert_equal(a[key], z[key])
    data = a["data"]
    if p == "recent":
        b = np.load(s.file("974b", p))
        data[61:, b["allcol"], :7] = b["combined"]
    group, seg = segments(x, base, data)
    assert not ((group >= 0) & z["blocked"]).any()
    data[661:] = 1
    g2, r2 = segments(x[:601], base[:601], data[:662])
    np.testing.assert_equal(g2[:600], group[:600])
    np.testing.assert_equal(r2[:, :600], seg[:, :600])
    assert (r2[0, 600] != seg[0, 600]).any()
    f = OUT / f"{p}.npz"
    np.savez(f, days=z["days"], group=group, seg=seg)
    f.with_suffix(".sha").write_text(s.sha(f))
    log(p, "frozen")


def evaluate(p, rng):
    f = OUT / f"{p}.npz"
    assert s.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    g = z["group"]
    h = s.ROOT / "independent500_10" / p / "history.npz"
    assert s.sha(h) == s.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    np.testing.assert_equal(y.sum(1), np.load(h)["miss"])
    ref = pd.read_csv(s.file(5653, p).parent / f"{p}_daily.csv", dtype={"day": str})
    np.testing.assert_equal(ref.day.to_numpy(), z["days"])
    np.testing.assert_equal(ref.miss, y.sum(1))
    i, k = np.where(g >= 0)
    code = (60 * i + g[i, k]) * 5
    labels = y[i, k]
    vals = {}
    size = []
    for lag, r in zip(LAGS, z["seg"], strict=True):
        ix = code + r[i, k]
        n, t = [
            np.bincount(ix, weights=w, minlength=len(g) * 300).reshape(len(g), 60, 5).astype(float)
            for w in (None, labels)
        ]
        for name, left, right in [
            ("all", [2, 3, 4], [0, 1]),
            ("near", [2], [1]),
            ("large", [4], [2, 3]),
        ]:
            a, b, ha, hb = [mat[:, :, j].sum(2) for mat in (n, t) for j in (left, right)]
            denom = np.maximum(a + b, 1)
            total = (a * b / denom).sum(1)
            diff = ((ha * b - hb * a) / denom).sum(1) / np.where(total > 0, total, np.nan)
            vals[f"{name}_{lag}"] = diff
            size.append([np.mean((a * (b > 0)).sum(1)), np.mean((b * (a > 0)).sum(1))])
    d = pd.DataFrame(vals, index=z["days"])
    d.to_csv(OUT / f"{p}_daily.csv")
    annual = d.groupby(d.index.str[:4]).mean()
    annual.to_csv(OUT / f"{p}_annual.csv")
    ix = (rng.integers(len(g), size=(4000, 61, 1)) + np.arange(20)) % len(g)
    count = np.stack(
        [np.bincount(a, minlength=len(g)) for a in ix.reshape(4000, -1)[:, : len(g)]]
    ).astype(float)
    samples = count @ d.fillna(0).to_numpy() / (count @ d.notna().to_numpy())
    tab = pd.DataFrame(
        dict(
            period=p,
            diff=d.mean(),
            days=d.count(),
            positive=(annual > 0).sum(),
            a=np.array(size)[:, 0],
            b=np.array(size)[:, 1],
        )
    )
    return tab, samples - d.mean().to_numpy()


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                lags=LAGS,
                script=s.sha(Path(__file__)),
                inputs={
                    p: s.audit(p) + [s.sha(s.file(k, p)) for k in (4310, 5568, 5589, 5222)]
                    for p in s.PERIODS
                },
            )
        )
    )
    for p in s.PERIODS:
        freeze(p)
    rng = np.random.default_rng(5655)
    stats, samples = zip(*(evaluate(p, rng) for p in s.PERIODS), strict=True)
    result = pd.concat(stats)
    draw = np.column_stack(samples)
    sd = draw.std(0)
    radius = sd * np.quantile(abs(draw / sd).max(1), 0.95)
    result["lo"] = result["diff"] - radius
    result["hi"] = result["diff"] + radius
    result.to_csv(OUT / "summary.csv")
    log(result[(result.lo > 0) | (result.hi < 0)].to_string())
