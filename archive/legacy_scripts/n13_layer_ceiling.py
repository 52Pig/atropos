from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from n13_vote_age import KS
from n13_minute_phase import log
import n13_peer_partition as src
from n13_rebound_level import inputs

OUT = src.ROOT / "independent500_5616"
BINS = [2, 5, 10, 20, 50, 100]


def prepare(p):
    z, x, h, g, base = inputs(p)
    v = x[:, 0]
    sets = []
    for k in KS:
        f = src.file(k, p)
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        a = np.load(f)
        for key in ("days", "symbols", "vol", "blocked"):
            np.testing.assert_equal(a[key], z[key])
        sets.append(a["orders"][:, int(k != 5590) :])
    orders = np.concatenate(sets + [base[:, None, :]], axis=1).astype(np.int32)
    assert orders.shape == (len(base), 70, 500)
    assert (np.diff(np.sort(orders, axis=-1), axis=-1) > 0).all()
    scores = v[np.arange(len(v))[:, None, None], orders]
    assert scores.min() > 0 and scores.max() <= 1
    assert not z["blocked"][np.arange(len(v))[:, None, None], orders].any()
    # Each tail repeats the reference, masking duplicates.
    budget = np.zeros((len(v), len(BINS), 100), np.int16)
    used = np.zeros((len(v), 70, len(v[0])), bool)
    used[np.arange(len(v))[:, None, None], np.arange(70)[None, :, None], orders] = True
    duplicate = used[
        np.arange(len(v))[:, None, None], np.arange(70)[None, :, None], base[:, None, :]
    ]
    del used
    for i, b in enumerate(BINS):
        t = np.ceil(scores[:, -1].astype(float) * b).astype(int) - 1
        np.add.at(budget[:, i], (np.arange(len(v))[:, None], t), 1)
    f = OUT / f"{p}.npz"
    np.savez(f, orders=orders, scores=scores, duplicate=duplicate, budget=budget, days=z["days"])
    f.with_suffix(".sha").write_text(src.sha(f))
    log(p, "frozen")


def measure(p):
    f = OUT / f"{p}.npz"
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    a = np.load(f)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    assert m.min() > 0
    orders, scores, dup, budget = [a[k] for k in ("orders", "scores", "duplicate", "budget")]
    output = []
    for i, row in enumerate(orders):
        if i % 200 == 0:
            log(p, i)
        idx = np.concatenate([row, np.broadcast_to(row[-1], row.shape)], 1)
        hit = y[i, idx]
        s = np.concatenate([scores[i], np.broadcast_to(scores[i, -1], row.shape)], 1).astype(float)
        for j, b in enumerate(BINS):
            group = np.ceil(s * b).astype(np.int32) - 1
            group[:, 500:][dup[i]] = b
            key = (group + np.arange(70, dtype=np.int32)[:, None] * (b + 1)).ravel()
            # Stable concatenation of each ordered group followed by its reference fills.
            size = np.bincount(key, minlength=70 * (b + 1))
            cap = np.tile(np.r_[budget[i, j, :b], 0], 70)
            assert (size >= cap).all() and cap.sum() == 35000
            start = size.cumsum() - size
            pos = np.argsort(key, kind="stable")
            prefix = np.r_[0, hit.ravel()[pos].cumsum()]
            gains = (prefix[start + cap] - prefix[start]).reshape(70, b + 1)
            assert gains[-1].sum() == hit[-1, :500].sum()
            output.append([i, b, m[i], gains[-1].sum(), gains.sum(1).max(), gains.max(0).sum()])
    df = pd.DataFrame(output, columns="i bins miss ctrl best split".split())
    df.to_csv(OUT / f"{p}_bounds.csv", index=False)
    for b, t in df.groupby("bins"):
        log(
            p,
            b,
            (t.ctrl / t.miss).mean(),
            (t.best / t.miss).mean(),
            (t.split / t.miss).mean(),
            (t.split / t.miss >= 0.3).sum(),
        )


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                bins=BINS,
                script=src.sha(Path(__file__)),
                inputs={
                    p: src.audit(p) + [src.sha(src.file(k, p)) for k in [4310, *KS]]
                    for p in src.PERIODS
                },
            )
        )
    )
    for p in src.PERIODS:
        prepare(p)
    for p in src.PERIODS:
        measure(p)
