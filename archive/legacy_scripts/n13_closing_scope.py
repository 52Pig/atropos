"""Vote before evaluation. Perfect selection bounds never return candidate IDs."""

from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as s
from n13_minute_phase import log

OUT = s.ROOT / "independent500_5694"
SETS = ["main", "blend", "all", "local"]


def inputs(p):
    f = s.file(4310, p)
    assert s.sha(f) == s.read(f.with_suffix(".json"))[0]
    z = np.load(f)
    days = z["days"]
    base = z["orders"][:, s.read(f.parent / "plan.json")["names"].index("steadyTilt")]
    block = np.load(s.file(5353, p))["ranks"].any(1)
    groups = {k: [base] for k in SETS}
    for n in (5684, 5686, 5688, 5690, 5692):
        f = s.file(n, p)
        assert s.sha(f) == f.with_suffix(".sha").read_text()
        a = np.load(f)
        np.testing.assert_equal(a["blocked"], block)
        np.testing.assert_equal(a["days"], days)
        if n == 5684:
            sym = a["symbols"]
        np.testing.assert_equal(sym, a["symbols"])
        for i, (name, x) in enumerate(
            zip(
                s.read(f.parent / "plan.json")["names"], a["orders"].transpose(1, 0, 2), strict=True
            )
        ):
            assert x.shape == base.shape == (len(days), 500)
            assert not block[np.arange(len(days))[:, None], x].any()
            assert (np.diff(np.sort(x, axis=1), axis=1) > 0).all()
            if i == 0:
                continue
            groups["all"].append(x)
            if not name.startswith(("pure", "raw")):
                groups["blend"].append(x)
            if i == 1:
                groups["main"].append(x)
            if n in (5688, 5690):
                groups["local"].append(x)
    return days, sym, groups


def freeze(p):
    days, sym, g = inputs(p)
    picks = {}
    for k, arr in g.items():
        rows = []
        for i, base in enumerate(arr[0]):
            votes = np.bincount(np.concatenate([x[i] for x in arr]), minlength=len(sym))
            ids = np.flatnonzero(votes)
            prior = np.full(len(sym), 501)
            prior[base] = np.arange(500)
            rows.append(ids[np.lexsort((sym[ids], prior[ids], -votes[ids]))[:500]])
        picks[k] = np.stack(rows)
    f = OUT / f"{p}.npz"
    np.savez(f, days=days, **picks)
    f.with_suffix(".sha").write_text(s.sha(f))
    log(p, "frozen")


def evaluate(p):
    days, sym, g = inputs(p)
    f = OUT / f"{p}.npz"
    assert s.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    h = s.ROOT / "independent500_10" / p / "history.npz"
    assert s.sha(h) == s.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    assert m.min() > 0
    row = np.arange(len(m))[:, None]
    data = []
    for k, arr in g.items():
        mask = np.zeros_like(y)
        best = np.zeros_like(m)
        for a in arr:
            mask[row, a] = True
            best = np.maximum(best, y[row, a].sum(1))
        assert mask[row, z[k]].all()
        hits = y[row, z[k]].sum(1)
        cap = np.minimum(500, (mask & y).sum(1))
        assert (cap >= np.maximum(best, hits)).all()
        data.append(
            pd.DataFrame(
                dict(
                    day=days,
                    scope=k,
                    lists=len(arr),
                    size=mask.sum(1),
                    miss=m,
                    vote=hits / m,
                    hits=hits,
                    best=best / m,
                    cap=cap / m,
                )
            )
        )
    df = pd.concat(data)
    df.to_csv(OUT / f"{p}_daily.csv", index=False)
    t = df.groupby("scope").mean(numeric_only=True)
    t.to_csv(OUT / f"{p}_summary.csv")
    log(p, t.to_string())


if __name__ == "__main__":
    OUT.mkdir()
    (OUT / "script.sha").write_text(s.sha(Path(__file__)))
    for p in s.PERIODS:
        freeze(p)
    for p in s.PERIODS:
        evaluate(p)
