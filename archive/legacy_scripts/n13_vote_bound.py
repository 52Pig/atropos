import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
import n13_peer_partition as src
from n13_state_resolution import expected

OUT = src.ROOT / "independent500_5610"


def monotone(n, h):
    stack = []
    for a, b in zip(n[::-1], h[::-1], strict=True):
        if a == 0:
            continue
        while stack and stack[-1][1] * a < b * stack[-1][0]:
            c, d = stack.pop()
            a += c
            b += d
        stack.append((a, b))
    count, hit = np.array(stack).T
    return expected(count, hit, hit / count, 500)


def audit(p):
    f = src.file(5609, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    return src.audit(p) + [src.sha(f)]


def describe(p):
    z = np.load(src.file(5609, p))
    ok = z["vol"] > 0
    assert not (ok & z["blocked"]).any()
    counts = z["counts"].astype(int)
    assert counts.max() <= 69 and not counts[~ok].any()
    assert (counts.sum(1) == 69 * 500).all()
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0
    rows = []
    for i, row in enumerate(ok):
        votes = counts[i, row]
        hits = y[i, row]
        n = np.bincount(votes, minlength=70)
        t = np.bincount(votes, weights=hits, minlength=70)
        basic = expected(n, t, np.arange(70), 500)
        mono = monotone(n, t)
        perfect = expected(n, t, t / np.maximum(n, 1), 500)
        state = np.full(len(votes), 2)
        if i >= 5:
            valid = ok[i - 5 : i, row].all(0)
            state[valid] = (votes > counts[i - 5 : i, row].max(0))[valid]
        g = votes * 3 + state
        size = np.bincount(g)
        count = np.bincount(g, weights=hits)
        split = expected(size, count, count / np.maximum(size, 1), 500)
        assert np.all(np.diff([basic, mono, perfect, split]) >= -1e-7)
        rows.append(np.array([basic, mono, perfect, split, t[0], t[1:].sum()]) / m[i])
    df = pd.DataFrame(
        rows, index=z["days"], columns="basic monotone perfect split no_vote union".split()
    )
    df.to_csv(OUT / f"{p}.csv")
    log(p, df.mean(), df.groupby(df.index.str[:4]).mean())


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                script=src.sha(Path(__file__)),
                diagnostic_only=True,
                inputs={p: audit(p) for p in src.PERIODS},
            )
        )
    )
    for p in src.PERIODS:
        describe(p)
