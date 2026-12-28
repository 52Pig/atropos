import runpy
import sys
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import numpy as np
from n13_minute_phase import log
import n13_peer_partition as src
from n13_rebound_level import inputs

OUT = src.ROOT / "independent500_5638"
SCRIPTS = {5635: "n13_amount_breadth.py", 5636: "n13_density.py", 5637: "n13_density_change.py"}


class Captured(Exception):
    pass


def verify(p):
    panel = src.ROOT / src.PERIODS[p]
    bj = src.file("974b", p) if p == "recent" else None
    hashes = src.audit(p) + [src.sha(src.file(k, p)) for k in (4310, 5568, 5589, 5222)]
    z, x, h, g, b = inputs(p)
    axis = {k: z[k][:601] for k in ["days", "blocked", "vol", "orders", "groups"]}
    axis["symbols"] = z["symbols"]
    x[600:, 0] = np.where(x[600:, 0] > 0, 1.0001 - x[600:, 0], 0)
    x[600:, 1:] = np.where(x[600:, 1:] > 0, 1.0001 - x[600:, 1:], 0)
    oldload = np.load

    def poison(f, *args, **kwargs):
        obj = oldload(f, *args, **kwargs)
        if f == panel or f == bj:
            obj = dict(obj)
            if f == panel:
                obj["days"] = obj["days"][:601]
                obj["data"][661:, :, :7] = 1
            else:
                obj["combined"][600:] = 1
        if f == src.file(5636, p) and k == 5637:
            obj = dict(obj)
            obj["rarity"][600:] *= -1
        return obj

    hist = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(hist) == src.read(hist.with_suffix(".json"))["digest"]
    y = np.load(hist)["label"] == 1
    m = np.load(hist)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    assert m.min() > 0
    rows = []
    for k, name in SCRIPTS.items():
        f = src.file(k, p)
        path = Path(__file__).parent / name
        plan = src.read(f.parent / "plan.json")
        assert src.sha(path) == plan["script"] and plan["inputs"][p] == hashes + (
            [src.sha(src.file(5636, p))] if k == 5637 else []
        )
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        a = np.load(f)
        for key in ["days", "symbols", "vol", "blocked"]:
            np.testing.assert_equal(a[key], z[key])
        orders = a["orders"]
        assert (
            (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
            and orders.min() >= 0
            and orders.shape[2] == 500
        )
        assert (z["vol"][np.arange(len(m))[:, None, None], orders] > 0).all()
        assert not z["blocked"][np.arange(len(m))[:, None, None], orders].any()
        np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
        captured = []

        def stop(path, **kwargs):
            captured.append(kwargs["orders"])
            raise Captured

        freeze = runpy.run_path(str(path))["freeze"]
        freeze.__globals__["inputs"] = lambda _: (axis, x, h, g[:601], b)
        if k == 5637:
            freeze.__globals__["inputs"] = lambda _: (z, x, h, g, b)
        freeze.__globals__["OUT"] = OUT
        with patch.object(np, "load", poison), patch.object(np, "savez", stop):
            try:
                freeze(p)
            except Captured:
                pass
        (changed,) = captured
        np.testing.assert_equal(changed[:600], orders[:600])
        count = (changed[600] != orders[600]).sum()
        assert count > 0
        log(k, p, count)
        table = pd.read_csv(f.parent / f"{p}_summary.csv")
        daily = pd.read_csv(f.parent / f"{p}_daily.csv")
        np.testing.assert_equal(daily.miss.to_numpy(), m)
        np.testing.assert_equal(daily.day.to_numpy(), z["days"])
        for n, o in zip(plan["names"], orders.transpose(1, 0, 2), strict=True):
            for size in (300, 400, 500):
                hits = np.take_along_axis(y, o[:, :size], 1).sum(1)
                np.testing.assert_allclose(hits / m, daily[f"{n}_{size}"], atol=1e-12)
                r = table[(table.name == n) & (table.k == size)].iloc[0]
                np.testing.assert_allclose(
                    [r.rate, r.precision], [(hits / m).mean(), hits.mean() / size], rtol=1e-10
                )
                rows.append([k, n, size, len(m), m.sum(), count, r.rate, r.precision])
    df = pd.DataFrame(
        rows, columns="batch version k days miss changed_positions rate precision".split()
    )
    df.to_csv(OUT / f"{p}.csv", index=False)
    log(p, len(df))


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    for p in src.PERIODS:
        verify(p)
