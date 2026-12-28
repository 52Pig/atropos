"""Evaluation only. No orders are exported."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import n13_peer_partition as s
from n13_minute_phase import log

OUT = s.ROOT / "independent500_5648"


def evaluate(p):
    h = s.ROOT / "independent500_10" / p / "history.npz"
    assert s.sha(h) == s.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    assert m.min() > 0
    np.testing.assert_equal(m, y.sum(1))
    orders = {}
    for k, name in [(4310, "steadyTilt"), (5646, "joint"), (5647, "near")]:
        f = s.file(k, p)
        expected = (
            s.read(f.with_suffix(".json"))[0] if k == 4310 else f.with_suffix(".sha").read_text()
        )
        assert s.sha(f) == expected
        a = np.load(f)
        names = s.read(f.parent / "plan.json")["names"]
        orders[name] = a["orders"][:, names.index(name)]
        if k == 4310:
            days = a["days"]
        else:
            np.testing.assert_equal(days, a["days"])
            orders[name + "_pure"] = a["orders"][:, names.index("pure")]
            if k == 5646:
                ok = a["vol"] > 0
                assert not (ok & a["blocked"]).any()
            else:
                np.testing.assert_equal(ok, a["vol"] > 0)
                assert not (ok & a["blocked"]).any()
    tab = []
    daily = pd.DataFrame(dict(day=days, miss=m))
    rows = np.arange(len(m))[:, None]
    masks = {}

    def add(name, selected, hits):
        assert (hits <= selected).all()
        tab.append(
            [
                name,
                selected.mean(),
                hits.mean(),
                hits.sum() / max(1, selected.sum()),
                (hits / m).mean(),
            ]
        )
        daily[name] = hits / m

    for key, o in orders.items():
        assert o.shape == (len(m), 500) and o.min() >= 0
        assert ok[rows, o].all() and (np.diff(np.sort(o, axis=1), axis=1) > 0).all()
        mask = np.zeros_like(ok)
        mask[rows, o] = True
        masks[key] = mask
        for j in range(5):
            ix = o[:, j * 100 : (j + 1) * 100]
            hits = y[rows, ix]
            tag = f"{key}_{j + 1}"
            add(tag, np.full(len(m), 100), hits.sum(1))
            if key != "steadyTilt":
                unique = ~masks["steadyTilt"][rows, ix]
                add(tag + "_extra", unique.sum(1), (hits & unique).sum(1))
    votes = sum(masks[n].astype(int) for n in ["steadyTilt", "joint", "near"])
    groups = {f"votes_{i}": (votes == i) & ok for i in range(4)}
    groups["double_pure_extra"] = masks["joint_pure"] & masks["near_pure"] & ~masks["steadyTilt"]
    groups["outside"] = ~ok
    for key, mask in groups.items():
        add(key, mask.sum(1), (mask & y).sum(1))
    np.testing.assert_allclose(daily[[f"votes_{i}" for i in range(4)] + ["outside"]].sum(1), 1)
    daily["oracle"] = np.minimum((y & (votes > 0)).sum(1), 500) / m
    df = pd.DataFrame(tab, columns="group selected hits precision rate".split())
    df.to_csv(OUT / f"{p}.csv", index=False)
    daily.to_csv(OUT / f"{p}_daily.csv", index=False)
    log(p, daily.oracle.mean(), df.tail(6).to_string())


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "script.sha").write_text(s.sha(Path(__file__)))
    for period in s.PERIODS:
        evaluate(period)
