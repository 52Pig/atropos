import sys
import json
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd
import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5581"
NAMES = "risk cycle reverse friday wednesday placebo opposite".split()


def flags(day):
    d = date.fromisoformat(str(day))
    first = d.replace(day=1).weekday()
    friday = 15 + (4 - first) % 7
    wednesday = 22 + (2 - first) % 7
    return [0 <= anchor - d.day <= 4 for anchor in [friday, wednesday, friday - 14, wednesday - 14]]


def observed(data, row, groups):
    ok = (row > 0) & (data[:, :, :7] > 0).all((0, 2)) & np.isfinite(data[:, :, :7]).all((0, 2))
    x = data[:, ok].astype(float)
    hit = (x[4, :, 3] * x[4, :, 6] > 1.03 * x[0, :, 1] * x[0, :, 6]).astype(float)
    band = np.ceil(row[ok] * 10).astype(int) - 1
    avg = np.bincount(band, weights=hit) / np.maximum(1, np.bincount(band))
    signal = (hit - avg[band]) / max(0.05, hit.mean())
    count = np.bincount(groups[ok], minlength=9)
    assert count.min() > 0
    return np.bincount(groups[ok], weights=signal, minlength=9) / count


def select(i, stats, sym, groups, events, hist):
    v = stats[i, 0]
    ids = np.flatnonzero(v > 0)
    base = v[ids]
    sl = slice(max(0, i - 510), max(0, i - 5))
    data = hist[sl]
    assert np.isfinite(data).all()
    weights = np.zeros((4, 9))
    for j in np.flatnonzero(events[i]):
        sample = data[events[sl, j]]
        if len(sample) >= 12:
            weights[j] = sample.mean(0) - data.mean(0)
    f, w, p, q = weights[:, groups[i, ids]]

    def top(s):
        return ids[np.lexsort((sym[ids], -base, -(base + np.clip(0.5 * s, -0.2, 0.2))))[:500]]

    return np.stack([top(s) for s in [0, f + w, -f - w, f, w, p + q, -p - q]])


def freeze(p):
    src.audit(p)
    f = src.file(5568, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    panel = np.load(src.ROOT / src.PERIODS[p])
    days = z["days"]
    sym = z["symbols"]
    np.testing.assert_equal(days, panel["days"])
    np.testing.assert_equal(sym, panel["symbols"])
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    stats = np.load(src.file(2124, p))["stats"]
    np.testing.assert_equal(stats[:, 0], z["vol"])
    groups = (3 * np.ceil(stats[:, 2] * 3) + np.ceil(stats[:, 4] * 3) - 4).astype(int)
    events = np.asarray([flags(day) for day in days])
    hist = np.full((len(days), 9), np.nan)
    orders = []
    for i in range(len(days)):
        if i % 300 == 0:
            log(p, i)
        j = i - 6
        if j >= 0:
            hist[j] = observed(data[62 + j : 67 + j], stats[j, 0], groups[j])
        orders.append(select(i, stats, sym, groups, events, hist))
        if i in (100, 400, 900):
            prefix = data[: 61 + i]
            past = np.stack(
                [observed(prefix[62 + k : 67 + k], stats[k, 0], groups[k]) for k in range(i - 5)]
            )
            np.testing.assert_equal(
                orders[-1], select(i, stats[: i + 1], sym, groups[: i + 1], events[: i + 1], past)
            )
    orders = np.asarray(orders)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert (
        not np.load(src.file(5353, p))["ranks"]
        .any(1)[np.arange(len(days))[:, None, None], orders]
        .any()
    )
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    out = OUT / f"{p}.npz"
    np.savez(
        out,
        orders=orders,
        events=events,
        **{k: z[k] for k in ["days", "symbols", "blocked", "groups", "vol"]},
    )
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen", events.sum(0))


def report(p):
    events = np.load(OUT / f"{p}.npz")["events"]
    df = pd.read_csv(OUT / f"{p}_daily.csv")
    for i, n in [(0, "cycle"), (2, "placebo")]:
        flag = events[:, i : i + 2].any(1)
        delta = df[n + "_500"] - df.risk_500
        assert (delta[~flag] == 0).all()
        bound = np.where(flag, np.minimum(500, df.miss) / df.miss, df.control).mean()
        log(p, n, flag.sum(), delta[flag].mean(), bound)


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary="cycle",
                script=src.sha(Path(__file__)),
                inputs={p: src.audit(p) + [src.sha(src.file(5568, p))] for p in src.PERIODS},
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
        report(p)
