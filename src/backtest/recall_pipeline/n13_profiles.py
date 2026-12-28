"""Post-hoc full-population profiles. No candidate selection or refilling."""

import bisect
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .n13_evaluation import read
from .n13_validation import digest, write
from .r21_same_month_limit_up import _load_listing_dates, _load_st_timeline, _load_trading_calendar


def panel(root, market, ref, calendar, *, history=20):
    print(os.getpid(), time.ctime(), "panel")
    run = root.parent / "trial02"
    cfg = read(run / "plan.json")
    audit = read(run / "audit.json")
    cal = _load_trading_calendar(calendar)
    listing, refs = _load_listing_dates(ref)
    st, sha = _load_st_timeline(market / "point_in_time_status.csv")
    if sha != cfg["status"] or refs != cfg["listing"] or digest(calendar) != cfg["calendar"]:
        raise ValueError("metadata changed")
    days = cfg["dates"]
    first = list(map(str, cal)).index(days[0]) - history
    if first < 0 or history < 20:
        raise ValueError("insufficient warmup")
    dates = list(map(str, cal[first : first + history + len(days)]))
    if dates[history:] != days:
        raise ValueError("calendar")
    symbols = list(audit["files"])
    cols = "open high low close volume amount adj_factor prev_close".split()
    data = np.full((len(dates), len(symbols), len(cols)), np.nan)
    status = np.zeros((len(days), len(symbols)), dtype=bool)
    for i, s in enumerate(symbols):
        if i % 1000 == 0:
            print(i, time.ctime())
        path = market / "daily_market" / f"{s}.csv"
        if digest(path) != audit["files"][s]:
            raise ValueError(s)
        data[:, i] = pd.read_csv(path, index_col="date")[cols].reindex(dates).to_numpy()
        changes = st[s]
        pos = np.searchsorted([str(d) for d, _ in changes], days, side="right") - 1
        status[:, i] = (
            (pos >= 0)
            & ~np.array([v for _, v in changes])[pos]
            & (np.arange(len(days)) + first + history - 20 >= bisect.bisect_left(cal, listing[s]))
        )
    np.savez(root / "panel.npz", data=data, status=status, symbols=symbols, days=days)
    print(data.shape, time.ctime())


def profiles(window, status):
    """Exactly 21 consecutive sessions ending at T. Rows are days, columns securities."""
    if len(window) != 21:
        raise ValueError("21 sessions required")
    o, h, low_price, c, v, a, f, prev = window.transpose(2, 0, 1)
    p = c * f
    ok = status & ((p > 0) & (v > 0) & np.isfinite(p)).all(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = p[1:] / p[:-1] - 1
        sigma = ret.std(axis=0, ddof=1)
        pull = p[-1] / p[-6] - 1
        draw = p[-1] / p[:-1].max(axis=0) - 1
        amp = (h - low_price) / prev
        loc = (c[-1] - low_price[-1]) / (h[-1] - low_price[-1])
        gap = o[-1] * f[-1] / p[-2] - 1
        body = c[-1] / o[-1] - 1
        amount = a[-1] / np.median(a[:-1], axis=0)
        trend = a[-3:].mean(axis=0) / a[-13:-3].mean(axis=0)
        drift = p[-6] / p[0] - 1
        overnight = o[1:] * f[1:] / p[:-1] - 1
        intraday = c[1:] / o[1:] - 1
        high = ret.max(axis=0)
        low = ret.min(axis=0)
        breadth = (ret[-1, ok] > 0).mean() if ok.any() else np.nan
    q = sigma >= 0.04
    g = q & (pull < -0.05)
    active = (amp[-10:] >= 0.03).sum(axis=0) >= 7
    deep = draw < -0.15
    mild = (sigma >= 0.025) & (sigma < 0.04)
    dip = pull < -0.05
    reversal = (gap < -0.015) & (body > 0.01)
    dry = (trend < 0.75) & (trend > 0)
    rebound = (loc > 0.7) & (ret[-1] > 0)
    floor = (low_price[-1] * f[-1] < np.min(low_price[:-1] * f[:-1], axis=0)) & (
        p[-1] > np.min(low_price[:-1] * f[:-1], axis=0)
    )
    shock = (high >= 0.075) & (ret[-5:].max(axis=0) < 0.075)
    unpriced = (pull <= 0) & (pull >= -0.08)
    upside = (np.maximum(ret, 0) ** 2).sum(axis=0) > (np.minimum(ret, 0) ** 2).sum(axis=0)
    liquid = a[-20:].mean(axis=0) >= 5e7
    large = sigma >= 0.03
    adv = a[-20:].mean(axis=0)
    tradable = adv >= 2e7
    low_price_band = (c[-1] >= 3) & (c[-1] < 10)
    moderate = (adv >= 2e7) & (adv < 1e8)
    masks = {
        "G26": g,
        "G27": q & (pull <= 0),
        "G39": q | (active & deep),
        "P01": g & (breadth < 0.2),
        "P02": g & (breadth >= 0.2) & (breadth < 0.8),
        "P03": g & (breadth >= 0.8),
        "P04": g & dry,
        "P05": g & rebound,
        "P06": g & (drift > 0.10),
        "P07": g & (drift < 0),
        "P08": g & shock,
        "P09": g & (low <= -0.09),
        "P10": g & liquid,
        "P11": mild & dip,
        "P12": mild & dip & dry,
        "P13": mild & dip & (drift > 0.10),
        "P14": large & floor,
        "P15": large & reversal,
        "P16": large & dip & (loc < 0.25),
        "P17": large & dip & (amount > 1.8),
        "P18": large & dip & (amount < 0.6),
        "P19": shock & unpriced,
        "P20": shock & unpriced & dry,
        "P21": large & unpriced & upside,
        "P22": large & unpriced & ~upside,
        "P23": large
        & unpriced
        & (overnight.mean(axis=0) < -0.004)
        & (intraday.mean(axis=0) > 0.004),
        "P24": large
        & unpriced
        & (overnight.mean(axis=0) > 0.004)
        & (intraday.mean(axis=0) < -0.004),
        "P25": large & unpriced & (ret[-5:].std(axis=0) < 0.018) & dry,
        "P26": large & unpriced & (ret[-5:].std(axis=0) > 0.04) & (trend > 1.3),
        "P27": large & (high > 0.095) & (low > -0.06) & (pull <= 0),
        "P28": large & dip & (np.sum(ret[-5:] < 0, axis=0) >= 4),
        "P29": large & dip & floor & rebound,
        "P30": large & dip & dry & liquid,
        "P31": q & low_price_band & tradable,
        "P32": q & (c[-1] >= 10) & tradable,
        "P33": q & moderate,
        "P34": q & (adv >= 1e8),
        "P35": q & low_price_band & moderate,
        "P36": q & moderate & (pull <= 0),
        "P37": q & moderate & (pull > 0),
        "P38": q & moderate & (ret[-1] < -0.03),
        "P39": q & moderate & (ret[-1] > 0.03),
        "P40": q & moderate & low_price_band & (pull <= 0),
        "P41": q & moderate & (c[-1] >= 10) & (pull <= 0),
        "P42": q & (adv < 2e7),
        "P43": q,
    }
    return list(masks), np.stack(list(masks.values())) & ok


def freeze_profiles(root):
    print(os.getpid(), time.ctime(), "profiles")
    with np.load(root / "panel.npz") as raw:
        data, status, days, symbols = (raw[k] for k in ("data", "status", "days", "symbols"))
    packed = []
    for i, state in enumerate(status):
        if i % 300 == 0:
            print(i, time.ctime())
        names, masks = profiles(data[i : i + 21], state)
        packed.append(np.packbits(masks, axis=1))
    np.savez(root / "groups.npz", groups=packed, names=names, days=days, symbols=symbols)
    write(
        root / "profiles.json",
        dict(
            code=digest(Path(__file__)),
            panel=digest(root / "panel.npz"),
            groups=digest(root / "groups.npz"),
            names=names,
            role="descriptive only; same sample, no new holdings",
            price="T close, prior 20 sessions",
            seed=13,
            block=20,
        ),
    )
