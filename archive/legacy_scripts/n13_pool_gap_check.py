from pathlib import Path
import numpy as np
import pandas as pd
import n13_peer_partition as s
from n13_minute_phase import log

OUT = s.ROOT / "independent500_5669b"


def run(p):
    f = s.file(5668, p)
    assert s.sha(f) == f.with_suffix(".sha").read_text()
    assert s.read(f.parent / "plan.json")["inputs"][p] == s.audit(p) + [
        s.sha(s.file(k, p)) for k in (4310, 5568, 5589, 5222)
    ]
    z = np.load(f)
    panel = np.load(s.ROOT / s.PERIODS[p])
    np.testing.assert_equal(panel["days"], z["days"])
    np.testing.assert_equal(panel["symbols"], z["symbols"])
    data = panel["data"]
    if p == "recent":
        bj = np.load(s.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    good = np.zeros(data.shape[:2], bool)
    for i in range(0, len(data), 100):
        part = data[i : i + 100, :, :7]
        good[i : i + 100] = (np.isfinite(part) & (part > 0)).all(2)
    now = good[61:]
    full = np.logical_and.reduce([good[j : j + len(now)] for j in range(41, 62)])
    eligible = z["vol"] > 0
    assert not (eligible & ~full).any()
    blocked = np.load(s.file(5353, p))["ranks"].any(1)
    np.testing.assert_equal(blocked, z["blocked"])
    ref = s.file(4310, p)
    assert s.sha(ref) == s.read(ref.with_suffix(".json"))[0]
    base = np.load(ref)["orders"][:, s.read(ref.parent / "plan.json")["names"].index("steadyTilt")]
    rows = np.arange(len(now))[:, None]
    assert eligible[rows, base].all()
    h = s.ROOT / "independent500_10" / p / "history.npz"
    assert s.sha(h) == s.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(y.sum(1), m)
    assert m.min() > 0 and not (blocked & y).any()
    hits = y[rows, base].sum(1)
    df = pd.DataFrame(dict(day=z["days"], miss=m, control=hits / m, inside=(eligible & y).sum(1)))
    for name, mask in dict(
        today=~now, prior=now & ~full, other=full & ~eligible, outside=~eligible
    ).items():
        count = (mask & y).sum(1)
        df[name] = count
        df[name + "_share"] = count / m
        df[name + "_bound"] = np.minimum(500, hits + count) / m
    np.testing.assert_array_equal(df.today + df.prior + df.other, df.outside)
    np.testing.assert_array_equal(df.inside + df.outside, m)
    df.to_csv(OUT / f"{p}.csv", index=False)
    df.groupby(df.day.str[:4]).mean(numeric_only=True).to_csv(OUT / f"{p}_years.csv")
    log(p, df.mean(numeric_only=True).to_string())


if __name__ == "__main__":
    OUT.mkdir()
    (OUT / "script.sha").write_text(s.sha(Path(__file__)))
    for p in s.PERIODS:
        run(p)
