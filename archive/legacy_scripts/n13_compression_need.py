import sys
import numpy as np
import pandas as pd
from n13_minute_phase import log
import n13_peer_partition as src

OUT = src.ROOT / "independent500_5624"


def solve(m, lo, hi, cost, integer):
    order = np.argsort(cost * m, kind="stable")
    capacity = ((hi - lo) / m)[order]
    need = max(0.0, len(m) * 0.30 - (lo / m).sum())
    assert need <= capacity.sum()
    prefix = np.r_[0.0, capacity.cumsum()[:-1]]
    add = np.clip((need - prefix) * m[order], 0, (hi - lo)[order])
    if integer:
        add = np.where(prefix + capacity <= need, (hi - lo)[order], np.ceil(add))
    result = lo.astype(float)
    result[order] += add
    assert (result >= lo).all() and (result <= hi + 1e-8).all()
    assert 0.30 - 1e-10 <= (result / m).mean() <= 0.30 + 1 / (m.min() * len(m)) + 1e-10
    return result


def measure(p):
    f = src.file(5620, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    a = np.load(f)
    assert src.read(f.parent / "plan.json")["names"][2] == "support"
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"].astype(float)
    np.testing.assert_equal(m, y.sum(1))
    assert m.min() > 0
    union = np.zeros_like(y)
    union[np.arange(len(y))[:, None, None], a["lists"]] = True
    u = union.sum(1)
    pos = (y & union).sum(1)
    neg = u - pos
    assert min(pos) > 0 and min(neg) > 0 and min(u) >= 500
    bound = pd.read_csv(src.file(5621, p).parent / f"{p}.csv")
    rows = []
    for k in [300, 400, 500]:
        selected = a["orders"][:, 2, :k]
        assert np.take_along_axis(union, selected, axis=1).all()
        hit = np.take_along_axis(y, selected, axis=1).sum(1)
        lo = np.maximum(0, k - neg)
        hi = np.minimum(k, pos)
        ceiling = (hi / m).mean()
        np.testing.assert_allclose(bound.loc[bound.k == k, "oracle"], ceiling)

        def j(x):
            return np.mean(x / pos - (k - x) / neg)

        x = solve(m, lo, hi, 1.0, True)
        z = solve(m, lo, hi, 1.0 / pos + 1.0 / neg, False)
        opt = solve(m, hit, hi, 1.0, True)
        rows.append(
            [
                k,
                ceiling,
                (hit / m).mean(),
                hit.mean() / k,
                x.mean() / k,
                j(hit),
                j(z),
                (opt - hit).mean(),
                (0.30 / (pos / m).mean()),
            ]
        )
    df = pd.DataFrame(
        rows, columns="k perfect current precision min_precision J min_J swaps retention".split()
    )
    df.to_csv(OUT / f"{p}.csv", index=False)
    log(p, df.to_string(index=False))


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    for p in src.PERIODS:
        measure(p)
