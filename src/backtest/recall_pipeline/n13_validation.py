from pathlib import Path
import hashlib
import json
import bisect
import os
import time
import sys
import numpy as np
import pandas as pd
from .r21_same_month_limit_up import _load_listing_dates, _load_st_timeline, _load_trading_calendar


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2)


def signals(b):
    price = b.close * b.adj_factor
    ok = (price.gt(0) & b.volume.gt(0) & np.isfinite(price)).rolling(21).sum().eq(21)
    vol = price.pct_change(fill_method=None).rolling(20).std()
    ret = price.pct_change(5, fill_method=None)
    amp = (b.high - b.low) / b.prev_close.where(b.prev_close > 0)
    active = (amp.ge(0.03).rolling(10).sum() >= 7) & amp.rolling(10).count().eq(10)
    deep = price < 0.85 * price.shift().rolling(20).max()
    q = vol.ge(0.04)
    return pd.DataFrame(
        dict(score=vol, g26=q & (ret < -0.05), g27=q & (ret <= 0), g39=q | (active & deep))
    ).loc[ok & np.isfinite(vol)]


def audit(root, market, ref, calendar):
    print(os.getpid(), time.ctime(), sys.argv, flush=True)
    root.mkdir(parents=True, exist_ok=False)
    cal = _load_trading_calendar(calendar)
    dates = np.array([str(d) for d in cal])
    days = dates[(dates >= "2021-01-04") & (dates <= "2025-12-24")]
    if len(days) != 1207:
        raise ValueError(len(days))
    listing, refs = _load_listing_dates(ref)
    st, sthash = _load_st_timeline(market / "point_in_time_status.csv")
    cfg = dict(
        code=digest(Path(__file__)),
        status=sthash,
        calendar=digest(calendar),
        listing=refs,
        dates=days.tolist(),
        k=[20, 50, 100],
        versions=["g26", "g27", "g39"],
        rank="vol20 desc, symbol asc",
        cap=500,
        seed=13,
        gate=dict(
            days=0.8,
            mean_raw=50,
            precision=0.20,
            residual_share=0.01,
            random_lower_bound=0,
            merged_precision_delta_min=0,
            net_hits_min=0,
        ),
        labels=False,
    )
    write(root / "plan.json", cfg)
    hashes = {}
    parts = []
    idx = dates[(dates >= "2020-10-01") & (dates <= "2025-12-24")]
    for i, p in enumerate(sorted((market / "daily_market").glob("*.csv"))):
        if i % 500 == 0:
            print(i, time.ctime(), flush=True)
        sym = p.stem
        if sym not in listing or sym not in st:
            continue
        hashes[sym] = digest(p)
        b = pd.read_csv(
            p,
            index_col="date",
            usecols=["date", "close", "adj_factor", "volume", "high", "low", "prev_close"],
        ).reindex(idx)
        f = signals(b)
        f = f.loc[(f.index >= days[0]) & f.g39]
        age = bisect.bisect_left(cal, listing[sym]) + 20
        if age >= len(cal) or f.empty:
            continue
        changes = st[sym]
        pos = np.searchsorted([str(d) for d, _ in changes], f.index, side="right") - 1
        f = f.loc[
            (pos >= 0) & ~np.array([v for _, v in changes])[pos] & (f.index >= dates[age])
        ].copy()
        f["symbol"] = sym
        parts.append(f)
    df = pd.concat(parts).rename_axis("date")
    counts = df.groupby(level=0)[cfg["versions"]].sum().reindex(days, fill_value=0)
    counts.to_csv(root / "coverage.csv")
    print(counts.describe(), (counts > 0).mean(), flush=True)
    if (counts.mean() < 50).any() or ((counts > 0).mean() < 0.8).any():
        raise ValueError("audit")
    df.to_csv(root / "features.csv")
    write(
        root / "audit.json",
        dict(files=hashes, features=digest(root / "features.csv"), plan=digest(root / "plan.json")),
    )
