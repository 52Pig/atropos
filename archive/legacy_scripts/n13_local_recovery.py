import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as src
import n13_path_symmetry as diag
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5583"
NAMES = "risk joint reverse price defense rebound total pure".split()


def moments(index):
    high = low = 21
    falling = False
    for i in range(22, len(index)):
        if not falling and index[i] >= index[high]:
            high = low = i
            continue
        if index[i] < index[low]:
            low = i
        if index[low] <= 0.97 * index[high]:
            falling = True
        if falling and index[i] >= 1.03 * index[low]:
            yield high, low, i
            high = low = i
            falling = False


def test():
    x = [100.0] * 22 + [96, 94, 95, 97, 101, 96, 99]
    assert list(moments(x[:25])) == []
    assert list(moments(x)) == [(21, 23, 25), (26, 27, 28)]


def episodes(data):
    c, v, a, f = data[:, :, [3, 4, 5, 6]].astype(float).transpose(2, 0, 1)
    valid = (c > 0) & (v > 0) & (a > 0) & (f > 0) & np.isfinite(c + v + a + f)
    p = np.where(valid, c * f, np.nan)
    index = np.r_[1.0, np.cumprod(1 + np.nanmedian(p[1:] / p[:-1] - 1, axis=1))]
    assert np.isfinite(index).all()
    events = []
    cuts = list(moments(index))
    for end in range(61, len(index)):
        assert list(moments(index[: end + 1])) == [m for m in cuts if m[2] <= end]
    for high, low, i in cuts:
        ok = valid[high - 19 : i + 1].all(0)
        down = np.clip(np.log(p[low] / p[high]) - np.log(index[low] / index[high]), -0.1, 0.1)
        up = np.clip(np.log(p[i] / p[low]) - np.log(index[i] / index[low]), -0.1, 0.1)
        thin = a[high + 1 : low + 1].mean(0) < a[high - 19 : high + 1].mean(0)
        floor = np.minimum(down, up)
        score = np.stack([floor - 0.03 * thin, floor, down, up, down + up])
        events.append((high, low, i, ok, np.where(ok, score, 0)))
    return events


def select(i, events, v, sym):
    ids = np.flatnonzero(v > 0)
    base = v[ids]

    def top(x):
        return ids[np.lexsort((sym[ids], -base, -x))[:500]]

    obs = [event for event in events if i - 252 < event[2] <= i]
    if not obs:
        return np.tile(top(base), (len(NAMES), 1)), 0
    count = sum(t[3] for t in obs)[ids]
    score = sum(t[4] for t in obs)[:, ids] / (count + 3)
    score[:, count == 0] = np.nan
    a, b, c, d, e = pd.DataFrame(score.T).rank(pct=True).fillna(0.5).to_numpy().T - 0.5
    return np.stack([*[top(base + 0.25 * q) for q in [0, a, -a, b, c, d, e]], top(a)]), int(
        (count > 0).sum()
    )


def freeze(p):
    src.audit(p)
    panel = np.load(src.ROOT / src.PERIODS[p])
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    f = src.file(5568, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    v = z["vol"]
    s = z["symbols"]
    np.testing.assert_equal(z["days"], panel["days"])
    np.testing.assert_equal(s, panel["symbols"])
    events = episodes(data)
    pd.DataFrame(
        [list(t[:3]) + [t[2] - t[0]] for t in events],
        columns=["peak", "low", "recovery", "duration"],
    ).to_csv(OUT / f"{p}_events.csv", index=False)
    orders = []
    audit = []
    for i, row in enumerate(v):
        if i % 400 == 0:
            log(p, i)
        picks, count = select(61 + i, events, row, s)
        if i in (100, 400, 900):
            np.testing.assert_equal(select(61 + i, episodes(data[: 62 + i]), row, s)[0], picks)
        orders.append(picks)
        audit.append(count)
    orders = np.asarray(orders)
    np.testing.assert_equal(orders[:, 0], z["orders"][:, 0])
    assert (
        not np.load(src.file(5353, p))["ranks"]
        .any(1)[np.arange(len(v))[:, None, None], orders]
        .any()
    )
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    target = OUT / f"{p}.npz"
    np.savez(
        target,
        orders=orders,
        usable=audit,
        **{k: z[k] for k in ["days", "symbols", "blocked", "groups", "vol"]},
    )
    target.with_suffix(".sha").write_text(src.sha(target))
    log(p, "frozen", len(events), audit.count(0), np.mean(audit))


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    test()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary="joint",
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
