"""Measure excess repeat-hit frequency for preselected historical dates."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as s
from n13_minute_phase import log


OUT = s.ROOT / "independent500_5654"


def run(p, rng):
    f = s.file(5653, p)
    plan = s.read(f.parent / "plan.json")
    script = f.parent / "frozen.py"
    if not script.exists():
        script = Path(__file__).with_name("n13_split_recurrence.py")
    assert plan["script"] == s.sha(script)
    assert plan["inputs"][p] == s.audit(p) + [s.sha(s.file(k, p)) for k in (4310, 5568, 5589, 5222)]
    assert s.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    vol, days, sym, times, orders = [z[k] for k in ("vol", "days", "symbols", "chosen", "orders")]
    panel = np.load(s.ROOT / s.PERIODS[p])
    np.testing.assert_equal(panel["days"], days)
    np.testing.assert_equal(panel["symbols"], sym)
    data = panel["data"]
    if p == "recent":
        bj = np.load(s.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    h = s.ROOT / "independent500_10" / p / "history.npz"
    assert s.sha(h) == s.read(h.with_suffix(".json"))["digest"]
    hit = np.load(h)["label"] == 1
    m = hit.sum(1)
    np.testing.assert_equal(m, np.load(h)["miss"])
    assert m.min() > 0
    r = np.load(s.file(5353, p))["ranks"]
    assert not ((vol > 0) & r.any(1)).any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    assert orders.min() >= 0 and (vol[np.arange(len(m))[:, None, None], orders] > 0).all()
    daily = pd.read_csv(f.parent / f"{p}_daily.csv", dtype={"day": str})
    np.testing.assert_equal(daily.day.to_numpy(), days)
    np.testing.assert_equal(daily.miss, m)
    for name, o in zip(plan["names"], orders.transpose(1, 0, 2), strict=True):
        for k in (300, 400, 500):
            np.testing.assert_allclose(
                np.take_along_axis(hit, o[:, :k], 1).sum(1) / m, daily[f"{name}_{k}"], atol=1e-12
            )
    proxy = np.zeros_like(hit)
    excess = np.zeros((len(m), 3))
    coverage = np.zeros_like(excess)
    active = (times >= 0).all((1, 2, 3))
    half = sym.astype(int) % 2
    for i in range(6, len(m)):
        if i % 300 == 0:
            log(p, i)
        j = i - 6
        window = data[62 + j : 67 + j, :, :7]
        assert 67 + j == 61 + i
        good = (vol[j] > 0) & np.isfinite(window).all((0, 2)) & (window > 0).all((0, 2))
        x = window[:, good].astype(float)
        proxy[j, good] = x[-1, :, 3] * x[-1, :, 6] > 1.03 * x[0, :, 1] * x[0, :, 6]
        if not active[i]:
            continue
        for k in (0, 1):
            ix = np.flatnonzero((vol[i] > 0) & (half == k))
            bands = np.ceil(10 * vol[i, ix]).astype(int) - 1
            actual = hit[i, ix].astype(float)
            centered = (
                actual
                - (np.bincount(bands, weights=actual) / np.maximum(1, np.bincount(bands)))[bands]
            )
            dates = times[i, k]
            assert dates.max() <= j and dates.min() >= i - 130
            assert np.min(np.diff(np.sort(dates, axis=1), axis=1)) >= 5
            np.testing.assert_equal(dates[2], j - 5 * np.arange(10))
            overlap = proxy[dates[:, :, None], ix]
            count = overlap.sum(2)
            excess[i] += ((overlap * centered).sum(2) / np.maximum(count, 1)).mean(1) / 2
            coverage[i] += count.mean(1) / 2
    d = pd.DataFrame(
        dict(
            repeat=excess[:, 0],
            vs_far=excess[:, 0] - excess[:, 1],
            vs_last=excess[:, 0] - excess[:, 2],
            rate_far=daily.similar_500 - daily.distant_500,
            rate_last=daily.similar_500 - daily.recent_500,
        )
    )
    assert (d.loc[~active] == 0).all().all()
    d.index = days
    d.to_csv(OUT / f"{p}_daily.csv")
    d.groupby(d.index.str[:4]).mean().to_csv(OUT / f"{p}_annual.csv")
    log(p, "active", active.sum(), "intersection", coverage[active].mean(0))
    take = (rng.integers(len(m), size=(4000, 61, 1)) + np.arange(20)) % len(m)
    samples = d.to_numpy()[take.reshape(4000, -1)[:, : len(m)]].mean(1)
    return d.add_prefix(p + "_").mean(), samples - d.mean().to_numpy()


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    rng = np.random.default_rng(5654)
    estimates, draws = zip(*(run(p, rng) for p in s.PERIODS), strict=True)
    mu = pd.concat(estimates)
    mat = np.column_stack(draws)
    scale = mat.std(0)
    rad = scale * np.quantile(np.max(np.abs(mat / scale), axis=1), 0.95)
    report = pd.DataFrame(dict(mean=mu, lo=mu - rad, hi=mu + rad))
    report.to_csv(OUT / "summary.csv")
    log(report.to_string())
