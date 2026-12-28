import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
import n13_peer_partition as src
import n13_path_transition as exp
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5575"


def freeze(p, rng):
    src.audit(p)
    panel = np.load(src.ROOT / src.PERIODS[p])
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    g = exp.states(data)[0][61:]
    z = np.load(src.file(5568, p))
    np.testing.assert_equal(z["days"], panel["days"])
    eligible = z["vol"] > 0
    assert not (eligible & np.load(src.file(5353, p))["ranks"].any(1)).any()
    g = np.where(g < 0, 24, g)
    perm = g.copy()
    order = np.zeros_like(g, dtype=np.int16)
    for i, row in enumerate(g):
        order[i] = rng.permutation(len(row))
        for k in range(5):
            ids = np.flatnonzero(eligible[i] & (row // 6 == k))
            perm[i, ids] = rng.permutation(row[ids])
    out = OUT / f"{p}.npz"
    np.savez(
        out,
        g=g.astype(np.int8),
        perm=perm.astype(np.int8),
        eligible=eligible,
        order=order,
        zero=z["votes"] == 0,
        days=z["days"],
    )
    out.with_suffix(".sha").write_text(src.sha(out))
    log(p, "frozen")


def diagnostic(p):
    f = OUT / f"{p}.npz"
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0
    for name, pool in [("full", z["eligible"]), ("outside", z["eligible"] & z["zero"])]:
        values = []
        for i, (state, perm, order) in enumerate(zip(z["g"], z["perm"], z["order"], strict=True)):
            ids = order[pool[i, order]]
            assert len(ids) >= 500
            halves = ids[::2], ids[1::2]
            hits = np.zeros(5)
            for a, b in [halves, halves[::-1]]:
                hits[0] += y[i, a[:250]].sum()
                for j, (group, train) in enumerate(
                    [(state // 6, b), (perm, b), (state, b), (state, a)], 1
                ):
                    cnt = np.bincount(group[train], minlength=25)
                    rate = np.bincount(group[train], weights=y[i, train], minlength=25)
                    rate = np.divide(rate, cnt, out=np.full(25, y[i, train].mean()), where=cnt > 0)
                    take = a[np.argsort(-rate[group[a]], kind="stable")[:250]]
                    hits[j] += y[i, take].sum()
            values.append(hits)
        df = pd.DataFrame(values, columns="random risk shuffle cross self".split())
        rate = df.div(m, axis=0)
        rate.to_csv(OUT / f"{p}_{name}.csv", index=False)
        diff = (rate.cross - rate.shuffle).to_numpy()
        rng = np.random.default_rng(5575)
        reps = []
        for _ in range(50):
            idx = (rng.integers(len(m), size=(100, 61, 1)) + np.arange(20)) % len(m)
            reps.extend(diff[idx.reshape(100, -1)[:, : len(m)]].mean(1))
        log(p, name, rate.mean().to_dict(), np.quantile(reps, [0.025, 0.975]))


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                seed=5575,
                diagnostic_only=True,
                script=src.sha(Path(__file__)),
                state=src.sha(Path(exp.__file__)),
                inputs={p: src.audit(p) + [src.sha(src.file(5568, p))] for p in src.PERIODS},
            )
        )
    )
    rng = np.random.default_rng(5575)
    for p in src.PERIODS:
        freeze(p, rng)
    for p in src.PERIODS:
        diagnostic(p)
