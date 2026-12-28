import numpy as np
import pandas as pd
import n13_peer_partition as s
from n13_minute_phase import log

out = s.ROOT / "independent500_5664"


def inspect(p):
    ref = s.file(4310, p)
    assert s.sha(ref) == s.read(ref.with_suffix(".json"))[0]
    z = np.load(ref)
    days = z["days"]
    base = z["orders"][:, s.read(ref.parent / "plan.json")["names"].index("steadyTilt")]
    blocked = np.load(s.file(5353, p))["ranks"].any(1)
    h = s.ROOT / "independent500_10" / p / "history.npz"
    assert s.sha(h) == s.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert not (y & blocked).any()
    mask = np.zeros_like(y)
    row = np.arange(len(m))[:, None]
    best = np.zeros_like(m)
    frames = []

    def add(idx):
        assert idx.shape == (len(days), 500) and not blocked[row, idx].any()
        assert (np.diff(np.sort(idx, axis=1), axis=1) > 0).all()
        mask[row, idx] = True
        np.maximum(best, y[row, idx].sum(1), out=best)

    def capture(label):
        cnt = (mask & y).sum(1)
        den = np.where(m > 0, m, np.nan)
        frames.append(
            pd.DataFrame(
                dict(
                    day=days,
                    source=label,
                    miss=m,
                    size=mask.sum(1),
                    outside=m - cnt,
                    whole=best / den,
                    oracle=np.minimum(cnt, 500) / den,
                    unlimited=cnt / den,
                )
            )
        )

    add(base)
    capture("reference")
    others = []
    for k in [5661, 5662, 5663]:
        f = s.file(k, p)
        assert s.sha(f) == f.with_suffix(".sha").read_text()
        a = np.load(f)
        np.testing.assert_equal(a["days"], days)
        np.testing.assert_equal(a["blocked"], blocked)
        orders = a["orders"]
        add(orders[:, 1])
        capture("plus" + str(k))
        others.extend(orders.transpose(1, 0, 2))
    for sel in others:
        add(sel)
    capture("all")
    df = pd.concat(frames)
    df.to_csv(out / f"{p}.csv", index=False)
    log(p, df.groupby("source", sort=False).mean(numeric_only=True).to_string())


if __name__ == "__main__":
    out.mkdir()
    for p in s.PERIODS:
        inspect(p)
