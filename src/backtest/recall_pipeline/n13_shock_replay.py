"""Replay exactly the frozen N13 market shocks on the earlier historical panel."""

from pathlib import Path
import bisect
import numpy as np
import pandas as pd
from .n13_market_shocks import shocks
from .n13_evaluation import read
from .n13_validation import digest, write
from .r21_same_month_limit_up import _load_listing_dates, _load_st_timeline, _load_trading_calendar


def replay(root, market, recall):
    original = read(root.parent / "discovery15" / "activation.json")
    if digest(Path(__file__).with_name("n13_market_shocks.py")) != original["source"]:
        raise ValueError("formula drift")
    plan = read(root.parent / "trial02" / "plan.json")
    listing, refs = _load_listing_dates(Path(plan["listing"][0]["path"]).parent.parent)
    calendar = Path(read(market / "pit_conversion_manifest.json")["conversion"]["benchmark"])
    if refs != plan["listing"] or digest(calendar) != plan["calendar"]:
        raise ValueError("reference drift")
    cal = _load_trading_calendar(calendar)
    dates = np.array(list(map(str, cal)))
    days = dates[(dates >= "2016-01-04") & (dates <= "2020-12-31")][:-5]
    if len(days) != 1213:
        raise ValueError(len(days))
    start = dates.searchsorted(days[0])
    index = dates[start - 61 : start + len(days)]
    status, sha = _load_st_timeline(market / "point_in_time_status.csv")
    files = [
        p
        for p in sorted((market / "daily_market").glob("*.csv"))
        if p.stem in status and p.stem in listing
    ]
    symbols = np.array([p.stem for p in files])
    cols = "open high low close volume amount adj_factor prev_close".split()
    bars = np.full((len(index), len(files), len(cols)), np.nan)
    state = np.zeros((len(days), len(files)), bool)
    hashes = {}
    for j, path in enumerate(files):
        if j % 500 == 0:
            print("input", j, len(files), flush=True)
        hashes[path.stem] = digest(path)
        bars[:, j] = pd.read_csv(path, index_col="date")[cols].reindex(index).to_numpy()
        changes = status[path.stem]
        pos = np.searchsorted([str(d) for d, _ in changes], days, side="right") - 1
        state[:, j] = (
            (pos >= 0)
            & ~np.array([v for _, v in changes])[pos]
            & (np.arange(len(days)) + start >= bisect.bisect_left(cal, listing[path.stem]) + 20)
        )
    valid = (
        np.isfinite(bars).all(axis=2)
        & (bars[:, :, 3] * bars[:, :, 6] > 0)
        & (bars[:, :, 4] > 0)
        & (bars[:, :, 5] > 0)
    )
    packed = []
    snapshots = []
    for i, day in enumerate(days):
        if i % 300 == 0:
            print(i, day, flush=True)
        ok = state[i] & valid[i : i + 62].all(0)
        names, flags, values = shocks(bars[i : i + 62], ok)
        packed.append(np.packbits(flags, axis=1))
        snapshots.append(values)
    if names != original["patterns"]:
        raise ValueError("groups")
    np.savez(
        root / "activation.npz",
        days=days,
        symbols=symbols,
        groups=packed,
        old=np.zeros_like(packed[0][0])[None, :].repeat(len(days), axis=0),
        market=snapshots,
    )
    write(
        root / "activation.json",
        dict(
            groups=digest(root / "activation.npz"),
            source=original["source"],
            patterns=names,
            status=sha,
            files=hashes,
            include_g39=True,
            criteria=original["criteria"],
            role="retrospective replay",
            recall=digest(recall / "manifest.json"),
        ),
    )
