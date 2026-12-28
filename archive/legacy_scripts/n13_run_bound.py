import sys
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log
import n13_run_audit as qa

OUT = qa.OUT


def inspect(p):
    f = src.file(5639, p)
    assert src.sha(f) == f.with_suffix(".sha").read_text()
    a = np.load(f)
    vol = a["vol"]
    counts = a["counts"]
    hist = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(hist) == src.read(hist.with_suffix(".json"))["digest"]
    y = np.load(hist)["label"] == 1
    m = np.load(hist)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0
    rng = np.random.default_rng(5640)
    records = []
    for i, v in enumerate(vol):
        if i % 300 == 0:
            log(p, i)
        ids = np.flatnonzero(v > 0)
        total, num, runs, longest = counts[i][:, ids].astype(int)
        assert (
            (num >= 0).all()
            and (num <= 4).all()
            and (num <= total).all()
            and (longest <= total).all()
        )
        assert ((total == 0) == (num == 0)).all()
        band = np.ceil(v[ids] * 5).astype(int) - 1
        mat = np.repeat(y[i, ids][None, :], 11, axis=0)
        for j in range(5):
            ix = np.flatnonzero(band == j)
            mat[1:, ix] = rng.permuted(mat[1:, ix], axis=1)
        first = total * 5 + num
        full = (first * 17 + runs) * 17 + longest
        for name, keys in zip(
            ["total", "separate", "all", "with_vol"],
            [total, first, full, full * 5 + band],
            strict=True,
        ):
            _, idx, n = np.unique(keys, return_inverse=True, return_counts=True)
            q = np.stack([np.bincount(idx, weights=lab) for lab in mat]) / n
            order = np.argsort(-q, axis=1)
            size = n[order]
            take = np.clip(500 - size.cumsum(1) + size, 0, size)
            assert (take.sum(1) == 500).all()
            cap = (take * np.take_along_axis(q, order, axis=1)).sum(1) / m[i]
            records.append([i, name, len(n), cap[0], cap[1:].mean()])
    df = pd.DataFrame(records, columns="i method groups oracle shuffled".split())
    table = df.groupby("method")[["groups", "oracle", "shuffled"]].mean()
    table.to_csv(OUT / f"{p}_bound.csv")
    log(p, table.to_string())


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    for p in src.PERIODS:
        qa.verify(p)
        inspect(p)
