import sys
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import n13_peer_partition as src
from n13_minute_phase import log
from n13_buyback_index import KEY

OUT = src.ROOT / "independent500_5580"


def read_years():
    records = []
    folder = src.ROOT / "independent500_5579"
    logs = (src.ROOT / "5579.log").read_text().splitlines()
    for year in range(2016, 2026):
        f = folder / f"{year}.json"
        assert sum(src.sha(f) in line for line in logs) == 1
        d = src.read(f)
        a = d["announcements"]
        assert len(a) == 30
        match = 0
        same = 0
        wall = 0
        for row in a:
            stamp = datetime.fromtimestamp(
                row["announcementTime"] / 1000, timezone(timedelta(hours=8))
            )
            assert stamp.year == year
            same += int(
                stamp.date().isoformat() in row["adjunctUrl"]
                and row["announcementId"] in row["adjunctUrl"]
            )
            wall += int(stamp.hour == stamp.minute == stamp.second == 0)
            match += int(KEY in row["announcementTitle"])
        records.append([year, d["totalRecordNum"], match, same, wall])
    df = pd.DataFrame(
        records, columns="year records literal path_match midnight".split()
    ).set_index("year")
    df.to_csv(OUT / "audit.csv")
    log(df.sum().to_dict())
    return df.records


def upper(m, years, hits, counts, k):
    gain = 0.0
    for y in np.unique(years):
        ids = np.r_[np.flatnonzero(years == y), np.flatnonzero(years == y + 1)[:k]]
        cap = np.minimum(500, m[ids]) - hits[ids]
        assert (cap >= 0).all()
        rank = np.argsort(m[ids], kind="stable")
        extra = np.diff(np.minimum(counts[y] * k, np.r_[0, np.cumsum(cap[rank])]))
        assert extra.sum() <= counts[y] * k
        gain += (extra / m[ids[rank]]).sum()
    return (hits / m).mean() + gain / len(m)


def check(p, counts):
    src.audit(p)
    h = src.ROOT / "independent500_10" / p / "history.npz"
    assert src.sha(h) == src.read(h.with_suffix(".json"))["digest"]
    y = np.load(h)["label"] == 1
    m = np.load(h)["miss"]
    np.testing.assert_equal(m, y.sum(1))
    assert m.min() > 0
    f = src.file(4310, p)
    assert src.sha(f) == src.read(f.with_suffix(".json"))[0]
    z = np.load(f)
    j = src.read(f.parent / "plan.json")["names"].index("steadyTilt")
    np.testing.assert_equal(z["days"], np.load(src.file(5353, p))["days"])
    years = pd.to_datetime(z["days"]).year.to_numpy()
    hits = y[np.arange(len(m))[:, None], z["orders"][:, j]].sum(1)
    rows = []
    for k in [1, 5, 10, 20, 60]:
        rows.append([k, upper(m, years, hits, counts, k), upper(m, years, hits * 0, counts, k)])
    df = pd.DataFrame(rows, columns="days union alone".split())
    df.to_csv(OUT / f"{p}.csv", index=False)
    log(p, df.to_string())


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    counts = read_years()
    for p in src.PERIODS:
        check(p, counts)
