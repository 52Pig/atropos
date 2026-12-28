"""Confirmation of market reversals and high-frequency alternatives, with fixed controls."""

from pathlib import Path
import numpy as np
import pandas as pd
from .n13_evaluation import read
from .n13_validation import digest, write


@np.errstate(invalid="ignore", divide="ignore")
def rebound(b, ok, states):
    if len(b) != 62 or not 1 <= len(states) <= 6:
        raise ValueError("history")
    op, h, lo, c, _, a, f, _ = b.transpose(2, 0, 1)
    p = c * f
    r = p[1:] / p[:-1] - 1
    dd = p[-1] / p[-21:-1].max(0) - 1
    five = p[-1] / p[-6] - 1
    amplitude = (h[1:] - lo[1:]) * f[1:] / p[:-1]
    m, _, _, _, draw, panic, width, burst = states[-1]
    hit = draw <= -0.20
    prior = len(states) > 1 and (states[:-1, 4] <= -0.2).any()
    panic_before = len(states) > 1 and (states[:-1, 5] >= 0.10).any()
    lifted = (m > 0) & (panic < 0.01)
    events = {
        "深跌且翻红": hit & (m > 0),
        "深跌且止跌": hit & (m >= -0.01) & (panic < 0.01),
        "深跌且放量": hit & (burst >= 1.2),
        "深跌且跌幅收窄": hit & (len(states) > 1) & (m > states[max(len(states) - 2, 0), 0]),
        "前五日深跌后翻红": prior & lifted,
        "前五日深跌后普涨": prior & (width >= 0.8),
        "前五日恐慌后翻红": panic_before & lifted,
        "前五日恐慌后普涨": panic_before & (width >= 0.8),
        "深跌且成交不萎缩": hit & (burst >= 1),
        "深跌且成交萎缩": hit & (burst < 1),
    }

    def top(v, k):
        idx = np.flatnonzero(ok & np.isfinite(v))
        mask = np.zeros_like(ok)
        mask[idx[np.argsort(-v[idx], kind="stable")[:k]]] = True
        return mask

    buckets = {
        "回撤15%": dd <= -0.15,
        "五日下跌": five < 0,
        "五日超跌100": top(-five, 100),
        "深回撤100": top(-dd, 100),
        "反弹滞后": r[-1] < m,
        "日内收强": (c[-1] - lo[-1]) > 0.7 * (h[-1] - lo[-1]),
    }
    rows = {"全池": ok}
    for name, flag in events.items():
        for label, mask in buckets.items():
            rows[name + label] = flag & mask
    hot = r >= 0.095
    locked = (h[-1] == lo[-1]) & hot[-1]
    rows.update(
        {
            "大涨一字": locked,
            "连两日涨9.5%": hot[-2:].all(0),
            "连三日涨9.5%": hot[-3:].all(0),
            "强势回踩": hot[-6:-1].any(0) & (r[-1] < 0) & (c[-1] > op[-1]),
            "放量反包": (r[-2] < -0.05) & (p[-1] > p[-3]) & (a[-1] > a[-2]),
        }
    )
    scores = {
        "五日涨幅": five,
        "五日跌幅": -five,
        "上行波动": np.maximum(r[-20:], 0).std(0),
        "成交突增": a[-1] / a[-21:-1].mean(0),
        "振幅中位数": np.median(amplitude[-20:], 0),
        "回撤": -dd,
        "振幅收缩": amplitude[-21:-1].mean(0) - amplitude[-1],
        "连续强势": r[-3:].min(0),
        "六十日涨幅": p[-1] / p[-61] - 1,
        "近期新高": p[-1] / p[-21:-1].max(0) - 1,
    }
    for name, score in scores.items():
        for k in (10, 30, 100):
            rows[f"{name}前{k}"] = top(score, k)
    return list(rows), np.stack(list(rows.values())) & ok


def freeze(root, parent, market=None):
    cfg = read(parent / "activation.json")
    if digest(parent / "activation.npz") != cfg["groups"]:
        raise ValueError("event fingerprint")
    with np.load(parent / "activation.npz") as x:
        days, symbols, old, base, states = (
            x[k] for k in ("days", "symbols", "old", "groups", "market")
        )
    if market is None:
        panel = parent.parent / "discovery06" / "panel.npz"
        if digest(panel) != cfg["panel"]:
            raise ValueError("panel")
        with np.load(panel) as x:
            bars = x["data"]
    else:
        calendar = Path(read(market / "pit_conversion_manifest.json")["conversion"]["benchmark"])
        from .r21_same_month_limit_up import _load_trading_calendar

        dates = np.array(list(map(str, _load_trading_calendar(calendar))))
        start = dates.searchsorted(days[0])
        index = dates[start - 61 : start + len(days)]
        if not np.array_equal(index[61:], days):
            raise ValueError("dates")
        bars = np.full((len(index), len(symbols), 8), np.nan)
        for j, sym in enumerate(symbols):
            if j % 500 == 0:
                print("input", j, flush=True)
            path = market / "daily_market" / (sym + ".csv")
            if digest(path) != cfg["files"][sym]:
                raise ValueError(sym)
            bars[:, j] = (
                pd.read_csv(path, index_col="date")[
                    "open high low close volume amount adj_factor prev_close".split()
                ]
                .reindex(index)
                .to_numpy()
            )
    packed = []
    for i, day in enumerate(days):
        if i % 300 == 0:
            print(day, flush=True)
        ok = np.unpackbits(base[i, 0], count=len(symbols)).astype(bool)
        names, flags = rebound(bars[i : i + 62], ok, states[max(i - 5, 0) : i + 1])
        packed.append(np.packbits(flags, axis=1))
    np.savez(root / "activation.npz", days=days, symbols=symbols, groups=packed, old=old)
    write(
        root / "activation.json",
        dict(
            groups=digest(root / "activation.npz"),
            parent=cfg["groups"],
            source=digest(Path(__file__)),
            patterns=names,
            criteria=cfg["criteria"],
            block=20,
            seed=13,
            include_g39=True,
            recall=cfg.get("recall"),
            role="post hoc",
        ),
    )
