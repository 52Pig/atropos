import numpy as np
import pandas as pd
import sys
import n13_peer_partition as src
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5572"


def breadth(data):
    p = data[:, :, 3].astype(float) * data[:, :, 6]
    ok = (
        (data[:, :, 4] > 0)
        & (data[:, :, 6] > 0)
        & (data[:, :, 3] > 0)
        & np.isfinite(data[:, :, [3, 4, 6]]).all(2)
    )
    good = ok[61:] & ok[60:-1]
    assert good.sum(1).min() > 0
    return ((p[61:] > p[60:-1]) & good).sum(1) / good.sum(1)


def freeze(p):
    src.audit(p)
    z = np.load(src.ROOT / src.PERIODS[p])
    data = z["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    b = breadth(data)
    for i in (100, 400, 900):
        assert b[i] == breadth(data[: 62 + i])[-1]
    f = OUT / f"{p}.npz"
    np.savez(f, b=b, days=z["days"])
    f.with_suffix(".sha").write_text(src.sha(f))
    log(p, "frozen")


def analyze(p):
    f = src.file(5571, p)
    b = OUT / f"{p}.npz"
    for t in [f, b]:
        assert src.sha(t) == t.with_suffix(".sha").read_text()
    np.testing.assert_equal(np.load(b)["days"], np.load(f)["days"])
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert (m > 0).all()
    o = np.load(f)["orders"][:, 0]
    a, d = (y[np.arange(len(y))[:, None, None], o] & (o >= 0)).sum(-1).T
    df = pd.DataFrame(dict(m=m, delta=a - d, pp=100 * (a - d) / m))
    for name, key in [
        ("size", pd.qcut(m, 4)),
        ("breadth", pd.cut(np.load(b)["b"], [-1, 0.3, 0.5, 0.7, 1])),
    ]:
        g = df.groupby(key, observed=True)
        r = g.mean().assign(days=g.size(), contribution=g.pp.sum() / len(m))
        np.testing.assert_allclose(r.contribution.sum(), df.pp.mean())
        r.to_csv(OUT / f"{p}_{name}.csv")
        log(p, name, r.to_string())


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        analyze(p)
