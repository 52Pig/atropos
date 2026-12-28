"""Independent timestamp selection, endpoint replays, budget and recall reconciliation."""

import io
import os
import sys
import time
from pathlib import Path
import json
import numpy as np
import pandas as pd
import orjson
import n13_phase_test as test
import n13_phase_history as hist
import n13_peer_partition as src
import n13_minute_phase as minute

OUT = src.ROOT / "independent500_5539"


def compare(day, sym):
    key = day.replace("-", "")
    path = minute.BASE / key[:4] / f"hs_quant_base_{key}.json"
    f = minute.OUT / f"{key}.npz"
    with np.load(f) as z:
        assert src.sha(path) == z["sha"].item()
        ids = z["idx"]
        original = z["out"][:, :2]
    codes = set(sym[ids])
    assert len(codes) == len(ids)
    records = {}
    for line in io.BytesIO(path.read_bytes()):
        ((code, bar),) = orjson.loads(line).items()
        if code in codes:
            assert code not in records and bar["i"]["trade_date"] == key
            amounts = [
                r[6]
                for r in bar["d"]
                if "0941" <= r[0][8:12] <= "1120" or "1311" <= r[0][8:12] <= "1450"
            ]
            assert len(amounts) == 200
            records[code] = amounts
    amount = np.array([records[c] for c in sym[ids]], dtype=np.float64)
    v = np.log(1 + amount)
    centered = v - np.repeat(v.reshape(len(ids), 40, 5).mean(2), 5, axis=1)
    centered -= centered.mean(0)

    def profile(segment):
        means = np.stack([segment[:, k::5].mean(1) for k in range(5)], axis=1)
        return means / np.maximum(np.sqrt((segment * segment).mean(1, keepdims=True)), 1e-10)

    am = profile(centered[:, :100])
    pm = profile(centered[:, 100:])
    calc = np.stack([(am * pm).mean(1), (am * pm[:, [4, 0, 1, 2, 3]]).mean(1)], axis=1)
    err = np.abs(calc - original)
    print(day, len(ids), err.max(), flush=True)
    assert err.max() < 1e-4
    return [day, len(ids), err.mean(), err.max()]


def audit(p):
    z = np.load(src.file(5518, p))
    days, v, sym = z["days"], z["vol"], z["symbols"]
    b = np.load(src.file(5353, p))
    np.testing.assert_array_equal(days, b["days"])
    blocked = np.any(b["ranks"] > 0, axis=1)
    dates = pd.to_datetime(days)
    ix = {0, len(days) - 1}
    for yr in dates.year.unique():
        subset = np.flatnonzero(dates.year == yr)
        ix.add(subset[len(subset) // 2])
    price = np.load(src.ROOT / src.PERIODS[p])["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        price[61:, bj["allcol"], :7] = bj["combined"]
    checked = []
    for i in sorted(ix):
        codes = sym.copy()
        if p == "recent":
            legacy = bj["legacy"][i]
            codes[bj["allcol"][legacy]] = bj["alltickers"][legacy]
        checked.append(compare(days[i], codes))
    pd.DataFrame(checked, columns=["day", "n", "mae", "max_error"]).to_csv(
        OUT / f"{p}_minutes.csv", index=False
    )
    coverage = pd.read_csv(test.OUT / f"{p}_coverage.csv")
    np.testing.assert_equal(coverage.day.values, days)
    totals = coverage.groupby(coverage.day.str[:4]).sum(numeric_only=True)
    totals["missing"] = totals.pool - totals.minute
    totals.to_csv(OUT / f"{p}_coverage.csv")
    print(totals.to_string(), flush=True)
    activation = src.read(minute.OUT / "activation.json")
    x = np.full((*v.shape, 6), np.nan, dtype=np.float32)
    for i, d in enumerate(days):
        key = d.replace("-", "")
        f = minute.OUT / f"{key}.npz"
        assert src.sha(f) == activation["cache"][key]
        with np.load(f) as q:
            assert q["day"].item() == key
            if len(q["idx"]):
                x[i, q["idx"]] = test.rank(q["out"][:, :6])
    amt = np.load(src.file(2124, p))["stats"][:, 2]
    ctrl = z["orders"][:, 0]
    orders = []
    for mod in [test, hist]:
        f = mod.OUT / f"{p}.npz"
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        frozen = np.load(f)
        np.testing.assert_equal(frozen["days"], days)
        np.testing.assert_equal(frozen["symbols"], sym)
        order = frozen["orders"]
        assert order.shape == (len(days), len(mod.NAMES), 500)
        assert order.min() >= 0 and not np.any(blocked[np.arange(len(days))[:, None, None], order])
        assert np.all(np.diff(np.sort(order, axis=2), axis=2) > 0)
        orders.append(order)
    for stop in (100, 400, 900):
        i = max(stop - 277, 0)
        w = slice(i, stop)
        direct = test.replay(days[w], sym, v[w], x[w])[0]
        historical = hist.replay(days[w], sym, v[w], x[w], amt[w], price[i : stop + 61], ctrl[w])[0]
        np.testing.assert_equal(orders[0][stop - 1], direct[-1])
        np.testing.assert_equal(orders[1][stop - 1], historical[-1])
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    archive = np.load(h)
    target = archive["label"] == 1
    assert not (target & blocked).any()
    m = target.sum(1)
    np.testing.assert_equal(m, archive["miss"])
    assert (m > 0).all() and m.sum() == (767202 if p == "recent" else 463912)
    for mod, order in zip([test, hist], orders):
        frame = pd.read_csv(mod.OUT / f"{p}_daily.csv")
        np.testing.assert_equal(frame.day.values, days)
        for j, name in enumerate(mod.NAMES):
            hits = np.take_along_axis(target, order[:, j], axis=1)
            for k in (300, 400, 500):
                np.testing.assert_allclose(
                    hits[:, :k].sum(1) / m, frame[f"{name}_{k}"], atol=1e-12, rtol=0
                )
    print("passed", p, len(m), m.sum(), flush=True)


if __name__ == "__main__":
    print(os.getpid(), sys.argv, time.ctime(), flush=True)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(dict(code=src.sha(Path(__file__)), cuts=[100, 400, 900]))
    )
    for p in src.PERIODS:
        audit(p)
