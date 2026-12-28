import sys
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5561"


def metrics(p):
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    src.audit(p)
    ranks = np.load(src.file(5353, p))["ranks"]
    assert ranks.shape[1] == 7 and ranks.max() <= 100
    blocked = ranks.any(1)
    assert not (blocked & y).any()
    rows = np.arange(len(y))[:, None]
    ref = src.file(4310, p)
    assert src.sha(ref) == src.read(ref.with_suffix(".json"))[0]
    ctrl = np.load(ref)["orders"][
        :, src.read(ref.parent / "plan.json")["names"].index("steadyTilt")
    ]
    denom = np.where(m > 0, m, np.nan)
    scores = {}
    for batch, main, other in [(5559, "similar", "reverse"), (5560, "net", "inverse")]:
        f = src.file(batch, p)
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        z = np.load(f)
        order = z["orders"]
        names = src.read(f.parent / "plan.json")["names"]
        days = z["days"]
        daily = pd.read_csv(f.parent / f"{p}_daily.csv")
        np.testing.assert_equal(days, daily.day.to_numpy())
        np.testing.assert_equal(m, daily.miss.to_numpy())
        np.testing.assert_equal(days, np.load(src.file(5353, p))["days"])
        assert order.shape == (len(days), len(names), 500)
        assert (
            order.min() >= 0
            and order.max() < y.shape[1]
            and (np.diff(np.sort(order, axis=2), axis=2) > 0).all()
        )
        assert not blocked[rows[:, None], order].any()
        assert (z["vol"][rows[:, None], order] > 0).all()
        base = y[rows, ctrl].sum(1) / denom
        np.testing.assert_allclose(base, daily.control, atol=1e-13, rtol=0)
        for j, name in enumerate(names):
            hits = np.cumsum(y[rows, order[:, j]], axis=1)
            for k in (300, 400, 500):
                np.testing.assert_allclose(
                    hits[:, k - 1] / denom, daily[f"{name}_{k}"], atol=1e-13, rtol=0
                )
        for col in ["control", "risk_500", other + "_500"]:
            scores[f"{p}_{main}_{col}"] = daily[main + "_500"] - daily[col]
        q = src.file(5558, p)
        csv = q.with_suffix(".csv")
        assert src.sha(q if batch == 5559 else csv) == src.read(f.parent / "plan.json")["macro"][p]
        raw = pd.read_csv(csv)
        np.testing.assert_equal(raw.day.to_numpy(), days.repeat(4))
        np.testing.assert_allclose(
            np.log(raw.settle / raw.previous), np.load(q)["change"].ravel(), atol=1e-10
        )
        swaps = pd.read_csv(f.parent / f"{p}_changes.csv").set_index("name")
        old = np.zeros_like(y)
        old[rows, ctrl] = True
        for j, name in enumerate(names):
            new = np.zeros_like(y)
            new[rows, order[:, j]] = True
            inc = new & ~old
            np.testing.assert_allclose(
                [inc.sum(), (inc & y).sum(), (old & ~new & y).sum()],
                swaps.loc[name, ["swaps", "gain", "loss"]].values * len(y),
            )
        for left, r in (
            [("near", "far"), ("spread", "common")]
            if batch == 5559
            else [("net", "price"), ("building", "closing")]
        ):
            scores[f"{p}_{left}_{r}"] = daily[left + "_500"] - daily[r + "_500"]
        log(p, batch, daily.filter(regex="_500$").mean().sort_values())
    df = pd.DataFrame(scores)
    df.groupby(pd.Series(days).str[:4]).mean().mul(100).to_csv(OUT / f"{p}_annual_pp.csv")
    log(p, len(days), int(m.sum()), int((m == 0).sum()))
    return df


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    rng = np.random.default_rng(5561)
    means = []
    reps = []
    for p in src.PERIODS:
        df = metrics(p)
        means.append(df.mean())
        blocks = []
        for _ in range(50):
            idx = (rng.integers(len(df), size=(100, 61, 1)) + np.arange(20)) % len(df)
            blocks.append(np.nanmean(df.to_numpy()[idx.reshape(100, -1)[:, : len(df)]], axis=1))
        reps.append(np.vstack(blocks))
    avg = pd.concat(means)
    err = np.hstack(reps) - avg.to_numpy()
    sd = err.std(0, ddof=1)
    cutoff = np.quantile(np.max(abs(err / sd), axis=1), 0.95)
    table = pd.DataFrame(dict(delta=avg, lo=avg - cutoff * sd, hi=avg + cutoff * sd)) * 100
    table.to_csv(OUT / "intervals_pp.csv")
    log(table)
