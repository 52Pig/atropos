import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5573"
NAMES = "risk flush high low draw amount reverse".split()


def conditions(data):
    p = data[:, :, 3].astype(float) * data[:, :, 6]
    ok = (data[:, :, [3, 4, 5, 6]] > 0).all(2) & np.isfinite(data[:, :, [3, 4, 5, 6]]).all(2)
    good = ok[1:] & ok[:-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(good, p[1:] / p[:-1] - 1, np.nan)
    amount = pd.Series(np.where(good, data[1:, :, 5], 0).sum(1, dtype=float))
    path = pd.Series(1 + np.nanmedian(r, axis=1)).cumprod()
    assert path.notna().all()
    dd = path / path.rolling(20).max() <= 0.95
    high = amount > amount.shift(1).rolling(20).median()
    return np.stack([dd, high], axis=1)[60:]


def freeze(p):
    src.audit(p)
    panel = np.load(src.ROOT / src.PERIODS[p])
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    flags = conditions(data)
    for i in (100, 400, 900):
        np.testing.assert_equal(flags[i], conditions(data[: 62 + i])[-1])
    f = src.file(5568, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    s = z["symbols"]
    x = np.load(src.file(2124, p))["stats"]
    np.testing.assert_equal(panel["days"], z["days"])
    np.testing.assert_equal(z["vol"], x[:, 0])
    orders = []
    for row, (d, a) in zip(x, flags, strict=True):
        ids = np.flatnonzero(row[0] > 0)
        v, pos = row[[0, 6]][:, ids]

        def top(sign):
            return ids[np.lexsort((s[ids], -v, -(v + sign * 0.25 * pos)))[:500]]

        h, lw = top(1), top(-1)
        orders.append(
            [
                top(0),
                lw if d and a else h,
                h,
                lw,
                lw if d else h,
                lw if a else h,
                h if d and a else lw,
            ]
        )
    orders = np.asarray(orders)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert not z["blocked"][np.arange(len(x))[:, None, None], orders].any()
    out = OUT / f"{p}.npz"
    np.savez(
        out,
        orders=orders,
        flags=flags,
        **{k: z[k] for k in ["vol", "groups", "blocked", "symbols", "days"]},
    )
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen", flags.all(1).sum())


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary="flush",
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
        df = pd.read_csv(OUT / f"{p}_daily.csv")
        flag = np.load(OUT / f"{p}.npz")["flags"].all(1)
        log(p, (df.miss > df.miss.quantile(0.75)).groupby(flag).mean())
