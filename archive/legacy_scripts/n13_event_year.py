import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
from n13_share_migration import inputs
import n13_peer_partition as src
import n13_path_symmetry as diag

OUT = src.ROOT / "independent500_5630"
NAMES = "risk lead shifted past recent annual inverse".split()


def events(data, days):
    days = np.asarray(days, dtype="datetime64[D]").astype(int)
    assert (np.diff(days) > 0).all()
    c, v, f = (data[:, :, j] for j in [3, 4, 6])
    valid = np.isfinite(c) & np.isfinite(v) & np.isfinite(f) & (c > 0) & (v > 0) & (f > 0)
    jump = np.zeros_like(valid)
    ratio = np.divide(
        f[1:].astype(float), f[:-1], out=np.zeros(f[1:].shape), where=valid[1:] & valid[:-1]
    )
    jump[1:] = (ratio >= 1.001) & (ratio < 2)
    prefix = np.zeros((len(days) + 1, len(f[0])), np.int16)
    np.cumsum(jump, axis=0, out=prefix[1:])

    def flag(a, b):
        lo = np.searchsorted(days, days - b)
        hi = np.searchsorted(days, days - a, side="right")
        assert (hi <= np.arange(len(days)) + 1).all()
        return prefix[hi] > prefix[lo]

    fresh = flag(0, 89)
    return np.stack(
        [flag(345, 364) & ~fresh, flag(285, 304) & ~fresh, flag(365, 384), fresh, flag(0, 364)],
        axis=1,
    )


def freeze(p):
    z, x, h, g, base = inputs(p)
    sym = z["symbols"]
    v = z["vol"]
    days = z["days"]
    panel = np.load(src.ROOT / src.PERIODS[p])
    np.testing.assert_equal(panel["days"], days)
    np.testing.assert_equal(panel["symbols"], sym)
    data = panel["data"][61:]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        np.testing.assert_equal(days, bj["days"])
        data[:, bj["allcol"], :7] = bj["combined"]
    flags = events(data, days)
    for i in (121, 603, 959):
        np.testing.assert_equal(events(data[:i], days[:i]), flags[:i])
    orders = np.empty((len(v), len(NAMES), 500), np.int32)
    orders[:, 0] = z["orders"][:, 0]
    for i, row in enumerate(v):
        if i % 300 == 0:
            log(p, i)
        ids = np.flatnonzero(row > 0)

        def top(t):
            return ids[np.lexsort((sym[ids], -row[ids], -t[ids]))[:500]]

        f = flags[i]
        orders[i, 1:] = [top(row + s) for s in [*(2.0 * f[:4]), 0.2 * f[4], -0.2 * f[4]]]
    assert not z["blocked"][np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    out = OUT / f"{p}.npz"
    np.savez(
        out,
        orders=orders,
        flags=flags,
        base=base,
        **{k: z[k] for k in ["vol", "blocked", "days", "symbols", "groups"]},
    )
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen")


def coverage(p):
    f = OUT / f"{p}.npz"
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    assert m.min() > 0
    valid = z["vol"] > 0
    base = z["base"]
    hits = np.take_along_axis(y, base, 1).sum(1)
    outside = valid.copy()
    outside[np.arange(len(y))[:, None], base] = False
    results = []
    for name, mask in zip(NAMES[1:6], z["flags"].transpose(1, 0, 2), strict=True):
        extra = (mask & outside & y).sum(1)
        size = (mask & valid).sum(1)
        results.append(
            (
                name,
                size.mean(),
                (size > 0).sum(),
                extra.mean(),
                np.mean(np.minimum(500, hits + extra) / m),
            )
        )
    df = pd.DataFrame(results, columns="name size days extra ceiling".split())
    df.to_csv(OUT / f"{p}_scope.csv", index=False)
    log(p, df.to_string(index=False))


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary=NAMES[1],
                script=src.sha(Path(__file__)),
                inputs={
                    p: src.audit(p) + [src.sha(src.file(k, p)) for k in (4310, 5568, 5589, 5222)]
                    for p in src.PERIODS
                },
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
        coverage(p)
