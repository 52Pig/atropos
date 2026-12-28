"""Same-day regime tests and evaluation-only headroom."""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as s
from n13_separate_runs import inputs
from n13_minute_phase import log

OUT = s.ROOT / "independent500_5660"
NAMES = ["majority", "market", "hot", "dispersion", "inverse"]


def state(w, ids):
    a = w[:, ids, :7].astype(float)
    assert len(a) == 21 and np.isfinite(a).all() and (a > 0).all()
    r = np.diff(np.log(a[:, :, 3] * a[:, :, 6]), axis=0)
    breadth = (a[-1, :, 3] * a[-1, :, 6] > 1.03 * (a[-5, :, 1] * a[-5, :, 6])).mean()
    lo, hi = np.quantile(r[-5:], [0.1, 0.9], axis=1)
    return np.median(r, axis=1).std(), breadth, (hi - lo).mean()


def select(values, b, c):
    flags = values > pd.DataFrame(values).shift().rolling(60).median().to_numpy()
    main = flags.sum(1) >= 2
    switches = np.column_stack([main, flags, ~main])
    switches[:60] = False
    return switches, np.where(switches[:, :, None], c[:, None], b[:, None])


def freeze(p):
    z, x, _, _, b = inputs(p)
    f = s.file(5658, p)
    assert s.sha(f) == f.with_suffix(".sha").read_text()
    a = np.load(f)
    c = a["orders"][:, s.read(f.parent / "plan.json")["names"].index("matched")]
    panel = np.load(s.ROOT / s.PERIODS[p])
    for key in ("days", "symbols"):
        np.testing.assert_equal(z[key], a[key])
        np.testing.assert_equal(z[key], panel[key])
    data = panel["data"]
    if p == "recent":
        bj = np.load(s.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    ok = x[:, 0] > 0
    assert not (ok & z["blocked"]).any()
    values = []
    for i in range(len(b)):
        if not i % 300:
            log(p, i)
        ids = np.flatnonzero(ok[i])
        values.append(state(data[41 + i : 62 + i], ids))
    values = np.array(values)
    switches, o = select(values, b, c)
    pert = values.copy()
    pert[600:] = 10
    replay = select(pert, b, c)[1]
    np.testing.assert_equal(o[:600], replay[:600])
    assert (o[600:] != replay[600:]).any()
    all_orders = np.concatenate([o, b[:, None], c[:, None]], axis=1)
    assert all_orders.min() >= 0 and all_orders.shape[2] == 500
    assert (np.diff(np.sort(all_orders, axis=2), axis=2) > 0).all()
    assert ok[np.arange(len(b))[:, None, None], all_orders].all()
    f = OUT / f"{p}.npz"
    np.savez(
        f,
        orders=o,
        b=b,
        c=c,
        values=values,
        switches=switches,
        days=z["days"],
        symbols=z["symbols"],
    )
    f.with_suffix(".sha").write_text(s.sha(f))
    log(p, "frozen")


def evaluate(p, rng):
    f = OUT / f"{p}.npz"
    assert s.sha(f) == f.with_suffix(".sha").read_text()
    h = s.ROOT / "independent500_10" / p / "history.npz"
    assert s.sha(h) == s.read(h.with_suffix(".json"))["digest"]
    a = np.load(f)
    y = np.load(h)["label"] == 1
    m = y.sum(1)
    np.testing.assert_equal(m, np.load(h)["miss"])
    assert m.min() > 0
    b, c = a["b"], a["c"]
    idx = np.arange(len(b))[:, None]
    base, alt = y[idx, b], y[idx, c]
    pool = np.zeros_like(y)
    pool[idx, b] = True
    pool[idx, c] = True
    hb, hc = base.sum(1), alt.sum(1)
    ref = pd.read_csv(s.file(5658, p).parent / f"{p}_daily.csv", dtype={"day": str})
    np.testing.assert_equal(ref.day.to_numpy(), a["days"])
    np.testing.assert_equal(m, ref.miss)
    np.testing.assert_allclose(ref.control, hb / m, atol=1e-12)
    np.testing.assert_allclose(ref.matched_500, hc / m, atol=1e-12)
    bounds = pd.DataFrame(
        dict(
            base=hb / m,
            alt=hc / m,
            gate=np.maximum(hb, hc) / m,
            slot=(base | alt).sum(1) / m,
            union=np.minimum(500, (pool & y).sum(1)) / m,
        ),
        index=a["days"],
    )
    assert (bounds["slot"] <= bounds["union"]).all()
    bounds.to_csv(OUT / f"{p}_bounds.csv")
    log(p, bounds.mean().to_dict())
    hits = y[np.arange(len(b))[:, None, None], a["orders"]].sum(2)
    np.testing.assert_equal(hits, np.where(a["switches"], hc[:, None], hb[:, None]))
    delta = (hits - hb[:, None]) / m[:, None]
    df = pd.DataFrame(delta, index=a["days"], columns=NAMES)
    df.to_csv(OUT / f"{p}_diff.csv")
    df.groupby(df.index.str[:4]).mean().to_csv(OUT / f"{p}_annual.csv")
    tab = pd.DataFrame(
        dict(
            period=p,
            signal=NAMES,
            active=a["switches"].sum(0),
            rate=(hits / m[:, None]).mean(0),
            precision=hits.mean(0) / 500,
            hits=hits.mean(0),
            diff=delta.mean(0),
        )
    )
    ix = (rng.integers(len(m), size=(4000, 61, 1)) + np.arange(20)) % len(m)
    return tab, delta[ix.reshape(4000, -1)[:, : len(m)]].mean(1) - delta.mean(0)


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                script=s.sha(Path(__file__)),
                names=NAMES,
                primary=NAMES[0],
                inputs={
                    p: s.audit(p) + [s.sha(s.file(k, p)) for k in (4310, 5568, 5589, 5222, 5658)]
                    for p in s.PERIODS
                },
            )
        )
    )
    for p in s.PERIODS:
        freeze(p)
    rng = np.random.default_rng(5660)
    tabs, draws = zip(*(evaluate(p, rng) for p in s.PERIODS), strict=True)
    tab = pd.concat(tabs)
    mat = np.column_stack(draws)
    sd = mat.std(0)
    radius = sd * np.quantile(abs(mat / sd).max(1), 0.95)
    tab["low"] = tab["diff"] - radius
    tab["high"] = tab["diff"] + radius
    tab.to_csv(OUT / "summary.csv", index=False)
    log(tab.to_string())
