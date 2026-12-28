from pathlib import Path
from collections import deque
import numpy as np
import pandas as pd
import n13_state_rotation as m
from n13_state_rotation import src, log

OUT = src.ROOT / "independent500_5678"


def replay(p):
    plan = src.read(m.OUT / "plan.json")
    assert src.sha(Path(m.__file__)) == plan["script"]
    assert [src.sha(src.file(k, p)) for k in (5671, 4310)] == plan["inputs"][p]
    f = src.file(5677, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    a = np.load(src.file(5671, p))
    b = src.file(4310, p)
    ref = np.load(b)["orders"][:, src.read(b.parent / "plan.json")["names"].index("steadyTilt")]
    panel = np.load(src.ROOT / src.PERIODS[p])
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    v, st, orders, sym = a["vol"], a["states"], z["orders"], a["symbols"]
    history = deque(maxlen=60)
    masks = np.zeros_like(v, dtype=bool)
    np.testing.assert_array_equal(a["days"], z["days"])
    np.testing.assert_array_equal(z["blocked"], np.load(src.file(5353, p))["ranks"].any(1))
    assert not z["blocked"][np.arange(len(v))[:, None, None], orders].any()
    tier = np.ceil(v * 10).astype(int) - 1
    for i in range(len(v)):
        if i % 400 == 0:
            log(p, i)
        masks[i, ref[i]] = True
        masks[i, orders[i, 1:]] = True
        if i >= 13:
            j = i - 6
            q = data[61 + j : 61 + i, :, :7].astype(float)
            ok = (v[j] > 0) & (st[j] >= 0) & (q > 0).all((0, 2)) & np.isfinite(q).all((0, 2))
            event = q[-1, ok, 3] * q[-1, ok, 6] > 1.03 * (q[1, ok, 1] * q[1, ok, 6])
            key = tier[j, ok], st[j, ok]
            n = np.zeros((10, 4), int)
            wins = np.zeros_like(n)
            np.add.at(n, key, 1)
            np.add.at(wins, key, event)
            rate = wins.sum(1) / np.maximum(1, n.sum(1))
            history.append(np.column_stack(((wins - rate[:, None] * n) / (30 + n), rate)))
        if len(history) < 60:
            assert (orders[i, 1:] == ref[i]).all()
            continue
        trailing = np.array(history)
        current = trailing[40:].mean(0)
        prior = trailing.mean(0)
        scores = [
            current,
            -current,
            trailing[-1],
            prior,
            trailing[4::5].mean(0),
            np.tile((current[:, 4] - prior[:, 4])[:, None], (1, 5)),
        ]
        eligible = np.flatnonzero(v[i] > 0)
        extra = np.setdiff1d(eligible, ref[i])
        ids = np.r_[ref[i], extra[np.lexsort((sym[extra], -v[i, extra]))]]
        for col, table in enumerate(scores, 1):
            adjustment = table[tier[i, ids], st[i, ids]]
            adjustment[st[i, ids] < 0] = 0
            rank = np.arange(len(ids)) - 100 * np.clip(adjustment / 0.05, -1, 1)
            np.testing.assert_array_equal(
                ids[np.lexsort((np.arange(len(ids)), rank))[:500]], orders[i, col]
            )
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    missed = y.sum(1)
    np.testing.assert_array_equal(missed, np.load(h)["miss"])
    assert missed.min() > 0
    inside = np.zeros_like(masks)
    inside[np.arange(len(v))[:, None], ref] = True
    df = pd.DataFrame(
        dict(day=z["days"], size=masks.sum(1), upper=np.minimum(500, (masks & y).sum(1)) / missed)
    )
    swaps = pd.read_csv(m.OUT / f"{p}_changes.csv").set_index("name")
    for name, idx in zip(m.NAMES[1:], orders.transpose(1, 0, 2)[1:], strict=True):
        df[name] = (~np.take_along_axis(inside, idx, axis=1)).sum(1)
        np.testing.assert_allclose(df[name].mean(), swaps.loc[name, "swaps"])
    df.to_csv(OUT / f"{p}.csv", index=False)
    log(p, df.mean(numeric_only=True).to_dict())


if __name__ == "__main__":
    OUT.mkdir()
    (OUT / "script.sha").write_text(src.sha(Path(__file__)))
    for p in src.PERIODS:
        replay(p)
