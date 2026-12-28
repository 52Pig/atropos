"""5721 Matched descriptive diagnostic for newly reached names."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import n13_peer_partition as s
from n13_minute_phase import log

out = s.ROOT / "independent500_5721"


def freeze(p):
    log(p, "start")
    f = s.file(5518, p)
    assert s.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    v = z["vol"]
    days = z["days"]
    panel = np.load(s.ROOT / s.PERIODS[p])
    np.testing.assert_equal(days, panel["days"])
    np.testing.assert_equal(z["symbols"], panel["symbols"])
    cash = panel["data"][:, :, 5].astype(float)
    if p == "recent":
        bj = np.load(s.file("974b", p))
        np.testing.assert_equal(days, bj["days"])
        cash[61:, bj["allcol"]] = bj["combined"][:, :, 5]
    valid = v > 0
    adv = pd.DataFrame(cash).rolling(20).median().values[61:]
    assert np.isfinite(adv[valid]).all() and (adv[valid] > 0).all()

    def bins(a, k):
        q = pd.DataFrame(np.where(valid, a, np.nan)).rank(axis=1, pct=True).values
        return np.nan_to_num(np.ceil(q * k) - 1).astype(np.uint8)

    cell = 5 * bins(v, 10) + bins(adv, 5)
    old = np.zeros_like(valid)
    rows = np.arange(len(v))[:, None, None]
    for k in (5713, 5715, 5717):
        path = s.file(k, p)
        assert s.sha(path) == path.with_suffix(".sha").read_text()
        data = np.load(path)
        np.testing.assert_equal(data["days"], days)
        a = data["orders"]
        assert valid[rows, a].all()
        if k != 5717:
            old[rows, a] = True
    tail = a[:, 0]
    base = np.zeros_like(valid)
    base[rows[:, :, 0], tail] = True
    new = []
    lost = []
    for x in a[:, 1:].transpose(1, 0, 2):
        mask = np.zeros_like(valid)
        mask[rows[:, :, 0], x] = True
        new.append(np.packbits(mask & ~old, axis=1))
        lost.append(np.packbits(base & ~mask, axis=1))
    path = out / f"{p}.npz"
    np.savez_compressed(path, days=days, cell=cell, new=new, lost=lost)
    path.with_suffix(".sha").write_text(s.sha(path))
    log(p, "frozen")


def evaluate(p):
    path = out / f"{p}.npz"
    assert s.sha(path) == path.with_suffix(".sha").read_text()
    z = np.load(path)
    h = s.ROOT / "independent500_10" / p / "history.npz"
    assert s.sha(h) == s.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    names = s.read(s.file(5717, p).parent / "plan.json")["names"][1:]
    daily = pd.DataFrame(index=z["days"])
    cell = z["cell"]
    records = []
    for name, u, w in zip(names, z["new"], z["lost"], strict=True):

        def stats(bits):
            i, j = np.nonzero(np.unpackbits(bits, axis=1, count=y.shape[1]))
            ids = i * 50 + cell[i, j]
            n = np.bincount(ids, minlength=len(y) * 50).reshape(-1, 50)
            hits = np.bincount(ids, weights=y[i, j], minlength=n.size).reshape(n.shape)
            return n, hits / np.maximum(n, 1)

        a, x = stats(u)
        b, t = stats(w)
        weights = np.minimum(a, b)
        matched = weights.sum(1)
        active = matched > 0
        daily[name] = ((x - t) * weights).sum(1) / np.where(active, matched, np.nan)
        records.append(
            [
                name,
                active.sum(),
                matched.mean(),
                matched.sum() / a.sum(),
                matched.sum() / b.sum(),
                (a.sum(1) - matched).mean(),
                (b.sum(1) - matched).mean(),
                daily[name].mean(),
            ]
        )
    tab = pd.DataFrame(
        records,
        columns="name days pairs covered_new covered_lost unmatched_new unmatched_lost delta".split(),
    )
    rng = np.random.default_rng(5721)
    n = len(y)
    weights = np.empty((4000, n))
    for i in range(len(weights)):
        ix = (rng.integers(n, size=((n + 19) // 20, 1)) + np.arange(20)) % n
        weights[i] = np.bincount(ix.ravel()[:n], minlength=n)
    den = weights @ daily.notna().to_numpy(float)
    boot = (weights @ daily.fillna(0).values) / np.where(den > 0, den, np.nan)
    width = np.nanquantile(np.nanmax(abs(boot - tab.delta.to_numpy()), axis=1), 0.975)
    tab["low"] = tab.delta - width
    tab["high"] = tab.delta + width
    tab.to_csv(out / f"{p}_summary.csv", index=False)
    daily.to_csv(out / f"{p}_daily.csv")
    log(p, tab.to_string(index=False))


if __name__ == "__main__":
    out.mkdir()
    (out / "plan.json").write_text(
        json.dumps(
            dict(
                script=s.sha(Path(__file__)),
                inputs={
                    p: [*s.audit(p), *[s.sha(s.file(k, p)) for k in (5518, 5713, 5715, 5717)]]
                    for p in s.PERIODS
                },
            )
        )
    )
    for p in s.PERIODS:
        freeze(p)
    for p in s.PERIODS:
        evaluate(p)
