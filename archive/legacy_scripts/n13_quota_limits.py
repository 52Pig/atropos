import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from n13_minute_phase import log
import n13_peer_partition as src

OUT = src.ROOT / "independent500_5591"


def audit(p):
    f = src.file(4310, p)
    g = src.file(5589, p)
    assert src.sha(g) == g.with_suffix(".sha").read_text()
    assert src.sha(f) == src.read(f.with_suffix(".json"))[0]
    np.testing.assert_equal(np.load(g)["days"], np.load(f)["days"])
    return src.audit(p) + [src.sha(f), src.sha(g)]


def check(p):
    f = src.file(4310, p)
    base = np.load(f)["orders"][:, src.read(f.parent / "plan.json")["names"].index("steadyTilt")]
    g = np.load(src.file(5589, p))["g"]
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0
    rows = []
    for row, b, t, n in zip(g, base, y, m.astype(int), strict=True):
        caps = np.bincount(row[b], minlength=270)
        targets = np.bincount(row[t & (row >= 0)], minlength=270)
        fixed = np.minimum(caps, targets).sum()
        active = min(500, targets[caps > 0].sum())
        full = min(500, targets.sum())
        need = (3 * int(n) + 9) // 10
        assert fixed <= active <= full
        rows.append(
            dict(
                fixed=fixed / n,
                active=active / n,
                full=full / n,
                available=(caps > 0).dot(targets) / n,
                needed=max(0, need - fixed) if need <= full else np.nan,
                **{f"move{k}": min(fixed + k, full) / n for k in (10, 25, 50, 100, 200)},
            )
        )
    df = pd.DataFrame(rows, index=np.load(f)["days"])
    df.to_csv(OUT / f"{p}.csv")
    log(p, df.mean(), df.needed.isna().sum(), df.needed.median())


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
        check(p)
