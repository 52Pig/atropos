"""Confirmed directional changes."""

import json
import sys
from pathlib import Path

import n13_path_symmetry as diag
import n13_peer_partition as src
import numpy as np
import pandas as pd
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5562"
NAMES = "risk extension reverse up downside both count live pure".split()


def waves(data):
    size = data.shape[1]
    start = np.full(size, np.nan)
    direction = np.zeros(size)
    peak = start.copy()
    buffer = np.zeros((60, 4, size))
    for i, row in enumerate(data):
        c, v, a = row[:, [3, 4, 6]].astype(float).T
        ok = (c > 0) & (a > 0) & (v > 0) & np.isfinite([c, v, a]).all(0)
        x = np.log(np.where(ok, c * a, 1)) / np.log1p(0.03)
        direction[~ok] = 0
        buffer[:, :, ~ok] = 0
        start = np.where(np.isnan(start), x, start)
        peak = np.where(direction * (x - peak) > 0, x, peak)
        flip = (direction * (peak - x) >= 1) & ok
        first = (direction == 0) & (abs(x - start) >= 1) & ok
        extra = np.minimum(4, abs(peak - start))
        up = flip & (direction > 0)
        down = flip & (direction < 0)
        buffer[i % 60] = [up, down, np.where(up, extra, 0), np.where(down, extra, 0)]
        direction = np.where(first, np.sign(x - start), np.where(flip, -direction, direction))
        start = np.where(ok, np.where(first | flip, x, start), np.nan)
        peak = np.where(first | flip, x, peak)
        if i >= 61:
            n, m, u, d = buffer.sum(0)
            u /= n + 2
            d /= m + 2
            yield np.stack(
                [
                    u - d,
                    u,
                    -d,
                    u + d,
                    n + m,
                    np.where(direction == 0, 0, np.clip(peak - start, -4, 4)),
                ]
            )


def select(raw, v, sym):
    ids = np.flatnonzero(v > 0)
    base = v[ids]

    def top(s):
        return ids[np.lexsort((sym[ids], -base, -s))[:500]]

    e, u, d, b, n, w = pd.DataFrame(raw[:, ids].T).rank(pct=True).to_numpy().T - 0.5
    return np.stack([*[top(base + 0.25 * q) for q in [0, e, -e, u, d, b, n, w]], top(e)])


def freeze(p, inputs):
    f = src.file(5518, p)
    assert inputs == [src.sha(f), *src.audit(p)]
    z = np.load(f)
    days, sym, v, blocked, groups = [z[k] for k in ("days", "symbols", "vol", "blocked", "groups")]
    panel = np.load(src.ROOT / src.PERIODS[p])
    np.testing.assert_equal(days, panel["days"])
    np.testing.assert_equal(sym, panel["symbols"])
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    np.testing.assert_equal(blocked, np.load(src.file(5353, p))["ranks"].any(1))
    orders = []
    audit = []
    for i, raw in enumerate(waves(data)):
        if i % 300 == 0:
            log(p, i, days[i])
        orders.append(select(raw, v[i], sym))
        audit.append([days[i], (raw[4, v[i] > 0] > 0).sum()])
    for i in (100, 400, 900):
        for raw in waves(data[: 62 + i]):
            pass
        np.testing.assert_equal(select(raw, v[i], sym), orders[i])
    orders = np.stack(orders)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert not blocked[np.arange(len(v))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    df = pd.DataFrame(audit, columns="day usable".split())
    df.to_csv(OUT / f"{p}_audit.csv", index=False)
    target = OUT / f"{p}.npz"
    np.savez(target, orders=orders, vol=v, blocked=blocked, days=days, symbols=sym, groups=groups)
    target.with_suffix(".sha").write_text(src.sha(target))
    log(p, "frozen", df.mean(numeric_only=True).to_dict())


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    inputs = src.read(src.ROOT / "independent500_5536/plan.json")["inputs"]
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                inputs=inputs,
                primary=NAMES[1],
                scripts=[src.sha(Path(x)) for x in [__file__, src.__file__, diag.__file__]],
                k=[300, 400, 500],
                target=0.3,
            )
        )
    )
    for p in src.PERIODS:
        freeze(p, inputs[p])
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
