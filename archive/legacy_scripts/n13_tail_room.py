"""Aggregate counterfactual only. Never generate security identifiers."""

from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as s
from n13_minute_phase import log

OUT = s.ROOT / "independent500_5709"


def run(p):
    f = s.file(5707, p)
    h = s.ROOT / "independent500_10" / p / "history.npz"
    assert s.sha(f) == f.with_suffix(".sha").read_text()
    assert s.sha(h) == s.read(h.with_suffix(".json"))["digest"]
    a = np.load(f)
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0
    eligible = a["vol"] > 0
    assert not (eligible & a["blocked"]).any()
    ids = a["orders"][:, s.read(f.parent / "plan.json")["names"].index("tail")]
    rows = np.arange(len(m))[:, None]
    assert eligible[rows, ids].all()
    hits = y[rows, ids]
    prefix = np.column_stack((np.zeros(len(m)), hits.cumsum(1)))[:, ::-1]
    np.testing.assert_allclose(prefix[:, 0] / m, pd.read_csv(f.parent / f"{p}_daily.csv").tail_500)
    k = np.arange(501)
    cap = np.minimum(500, (eligible & y).sum(1))[:, None]
    fixed = (np.minimum(cap, prefix + k) / m[:, None]).mean(0)
    free = (np.minimum(cap, prefix[:, [0]] + k) / m[:, None]).mean(0)
    assert (free >= fixed - 1e-12).all()
    previous = (prefix / m[:, None]).mean(0)
    weight = (1 / m).mean() * np.where(k > 0, k, np.nan)
    table = pd.DataFrame(
        dict(
            k=k,
            kept=previous,
            fixed=fixed,
            free=free,
            needed=(0.3 - previous) / weight,
            actual=(previous[0] - previous) / weight,
        )
    )
    table.to_csv(OUT / f"{p}.csv", index=False)
    log(
        p,
        "min_fixed/free",
        np.flatnonzero(fixed >= 0.3)[:1],
        np.flatnonzero(free >= 0.3)[:1],
        table.iloc[[0, 10, 20, 30, 50, 100, 200, 300, 500]].to_string(index=False),
    )


if __name__ == "__main__":
    OUT.mkdir()
    (OUT / "script.sha").write_text(s.sha(Path(__file__)))
    for p in s.PERIODS:
        run(p)
