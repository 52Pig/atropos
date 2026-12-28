import sys
from unittest.mock import patch
import numpy as np
import pandas as pd
import n13_support_history as replay
from n13_minute_phase import log
from n13_peer_partition import sha, read, file, ROOT, PERIODS, audit

OUT = ROOT / "independent500_5623"


def check(p):
    audit(p)
    panel = ROOT / PERIODS[p]
    original = file(5620, p)
    bj = file("974b", p) if p == "recent" else None
    symbols = np.load(panel)["symbols"]
    days = np.load(panel)["days"]
    blocked = np.load(file(5353, p))["ranks"].any(1)
    real = np.load

    def changed(f, *args, **kwargs):
        z = real(f, *args, **kwargs)
        if f not in (panel, original, bj):
            return z
        key, at = {panel: ("data", 661), original: ("lists", 600), bj: ("combined", 600)}[f]
        d = dict(z)
        if key == "lists":
            d[key][at:] = d[key][at:, ::-1].copy()
        else:
            d[key][at:] = 1
        return d

    with patch.object(replay, "OUT", OUT), patch.object(np, "load", changed):
        replay.freeze(p)
    before = real(file(5622, p))["orders"]
    after = real(OUT / f"{p}.npz")["orders"]
    np.testing.assert_equal(before[:600], after[:600])
    assert (before[600:] != after[600:]).any()
    log(p, "checked", 600, "changed", np.sum(before[600:] != after[600:]))
    hist = ROOT / "independent500_10" / p / "history.npz"
    assert sha(hist) == read(hist.with_suffix(".json"))["digest"]
    y = real(hist)["label"] == 1
    m = real(hist)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0
    records = []
    for k in [5614, 5615, "5617b", 5618, 5619, 5620, 5622]:
        f = file(k, p)
        assert sha(f) == f.with_suffix(".sha").read_text()
        z = real(f)
        for key, val in [("days", days), ("symbols", symbols), ("blocked", blocked)]:
            np.testing.assert_equal(z[key], val)
        data = pd.read_csv(f.parent / f"{p}_summary.csv")
        for name, a in zip(
            read(f.parent / "plan.json")["names"], z["orders"].transpose(1, 0, 2), strict=True
        ):
            assert a.shape == (len(days), 500) and a.min() >= 0 and a.max() < len(symbols)
            assert (
                np.all(np.diff(np.sort(a, axis=1), axis=1) > 0)
                and not np.take_along_axis(blocked, a, 1).any()
            )
            hits = np.take_along_axis(y, a, 1).sum(1)
            result = data[(data.k == 500) & (data.name == name)].iloc[0]
            np.testing.assert_allclose(
                [result.rate, result.precision], [(hits / m).mean(), hits.mean() / 500], rtol=1e-10
            )
            records.append(
                [k, name, len(days), m.sum(), hits.sum(), (hits / m).mean(), hits.mean() / 500]
            )
    df = pd.DataFrame(records, columns="id version days missed hits rate precision".split())
    df.to_csv(OUT / f"{p}_audit.csv", index=False)
    log(p, len(df), df.iloc[0].to_dict())


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    for p in PERIODS:
        check(p)
