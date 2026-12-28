"""N13 intraday volatility relative to a strictly trailing reference."""

from pathlib import Path
import numpy as np
from .n13_evaluation import read
from .n13_validation import digest, write


def profiles(history, ret, trend):
    if len(history) != 21:
        raise ValueError("20 prior sessions plus T required")
    prior = history[:-1]
    current = history[-1]
    median = np.median(prior, axis=0)
    ok = np.isfinite(history).all(0) & (history >= 0).all(0) & (median > 0) & np.isfinite(ret)
    ratio = np.divide(current, median, out=np.zeros_like(median), where=ok)
    surge = ratio >= 1.5
    high = current >= 0.025
    masks = {
        "参照组": ok,
        "收缩至八成以下": ratio < 0.8,
        "常态 [0.8,1.2)": (ratio >= 0.8) & (ratio < 1.2),
        "温和放大 [1.2,1.5)": (ratio >= 1.2) & (ratio < 1.5),
        "放大至少 1.5 倍": surge,
        "放大至少 2 倍": ratio >= 2,
        "超过此前 20 日最高": current > prior.max(0),
        "放大且盘中下跌": surge & (ret < 0),
        "放大且盘中上涨": surge & (ret > 0),
        "放大且盘中跌超 2%": surge & (ret < -0.02),
        "放大且盘中涨跌不足 1%": surge & (abs(ret) < 0.01),
        "放大且此前 3 日均低于中位数": surge & (prior[-3:] < median).all(0),
        "放大且昨日也高于历史中位数": surge & (prior[-1] > median),
        "历史中位数至少 3.5%": median >= 0.035,
        "历史中位数至少 3.5% 且当日未放大至 1.5 倍": (median >= 0.035) & ~surge,
    }
    flags = np.stack(list(masks.values())) & ok
    return list(masks), np.vstack([flags, flags & trend, flags & high, flags & high & trend])


def freeze(root):
    parent = root.parent / "discovery07"
    cfg = read(parent / "activation.json")
    path = parent / "activation.npz"
    if digest(path) != cfg["groups"]:
        raise ValueError("M masks")
    with np.load(path) as raw:
        days, symbols, old, groups = (raw[k] for k in ("days", "symbols", "old", "groups"))
    if len(days) != 1207 or not np.all(days[1:] > days[:-1]):
        raise ValueError("calendar")
    history = np.full((21, len(symbols)), np.nan)
    packed = []
    counts = []
    for i, day in enumerate(days):
        if i % 200 == 0:
            print("freeze", i, day, flush=True)
        date = day.replace("-", "")
        cache = parent / (date + ".npz")
        if digest(cache) != cfg["cache"][date]:
            raise ValueError(date)
        with np.load(cache) as raw:
            idx, x = raw["idx"], raw["out"]
            if raw["day"].item() != date:
                raise ValueError(date)
        eligible, trend = np.unpackbits(groups[i, [0, 29]], axis=1, count=len(symbols)).astype(bool)
        if not np.array_equal(np.sort(idx), np.flatnonzero(eligible)):
            raise ValueError(date)
        history = np.roll(history, -1, axis=0)
        history[-1] = np.nan
        history[-1, idx] = x[:, 12]
        ret = np.full(len(symbols), np.nan)
        ret[idx] = x[:, 0]
        names, masks = profiles(history, ret, trend)
        counts.append([len(idx), int(masks[0].sum())])
        packed.append(np.packbits(masks, axis=1))
    np.savez(root / "activation.npz", days=days, symbols=symbols, groups=packed, old=old)
    write(
        root / "activation.json",
        dict(
            groups=digest(root / "activation.npz"),
            parent=digest(parent / "activation.json"),
            source=digest(Path(__file__)),
            counts=counts,
            patterns=names,
            criteria=dict(daily=0.2, days=0.8, coverage=0.01),
            block=20,
            seed=13,
            role="diagnostic only",
            warmup=20,
            description="前 20 日仅预热。V00 为历史完整组，V15 限 A31，V30 限当日波动 ≥ 2.5%，V45 同时满足两者。倍数为 T 日盘中波动除以前 20 日中位数。盘中涨跌按开盘至 14:56 计算。",
        ),
    )
