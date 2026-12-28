"""N13 volume and price paths, with G39 retained as an attribution stratum."""

from pathlib import Path

import numpy as np
from .n13_evaluation import read
from .n13_validation import digest, write


@np.errstate(invalid="ignore", divide="ignore")
def structures(bars, rv, eligible, v31):
    if len(bars) != 62 or len(rv) != 21:
        raise ValueError("window ending at T")
    _, high, low, close, volume, amount, factor, _ = bars.transpose(2, 0, 1)
    price = close * factor
    prior = np.median(rv[:-1], axis=0)
    ok = eligible & np.isfinite(rv).all(0) & (prior > 0) & np.isfinite(bars).all((0, 2))
    if not np.array_equal(v31, ok & (rv[-1] >= 0.025) & (rv[-1] / prior < 0.8)):
        raise ValueError("V31 mismatch")
    dry = volume[-1] < np.median(volume[-21:-1], axis=0)
    fade = amount[-1] < 0.7 * amount[-6:-1].mean(0)
    pull = price[-1] <= price[-6]
    down = price[-1] < price[-2]
    support = (close[-1] - low[-1]) > 0.6 * (high[-1] - low[-1])
    trend = price[-2] > 1.3 * price[-62]
    climb = price[-2] > 1.5 * price[-62]
    tight = rv[-1] < prior
    active = prior >= 0.035
    fast = prior >= 0.045
    extreme = prior >= 0.055
    r = price[1:] / price[:-1] - 1
    hot = (r[-21:-1] >= 0.09).sum(0) >= 2
    turnover = amount[-1] / amount[-21:-1].mean(0)
    cool = (turnover < 1) & tight
    yesterday = (rv[-2] >= 0.025) & (rv[-2] < 0.8 * np.median(rv[:-2], axis=0))
    masks = {
        "完整组": ok,
        "V31": v31,
        "V31 缩量": v31 & dry,
        "V31 非缩量": v31 & ~dry,
        "V31 成交额降温": v31 & fade,
        "V31 五日未涨": v31 & pull,
        "V31 当日下跌": v31 & down,
        "V31 收盘较强": v31 & support,
        "V31 缩量收强": v31 & dry & support,
        "V31 缩量回调": v31 & dry & pull,
        "V31 前期强势": v31 & trend,
        "昨日收缩今日放量收强": yesterday & ~dry & support,
        "历史波动≥3.5%且量价降温": active & cool,
        "历史波动≥4.5%": fast,
        "历史波动≥4.5%且收缩": fast & tight,
        "历史波动≥4.5%且量价降温": fast & cool,
        "历史波动≥4.5%且五日未涨": fast & pull,
        "历史波动≥5.5%": extreme,
        "历史波动≥5.5%且收缩": extreme & tight,
        "历史波动≥5.5%且量价降温": extreme & cool,
        "前60日涨超30%": trend,
        "前60日涨超50%": climb,
        "前60日涨超30%且量价降温": trend & cool,
        "前60日涨超50%且量价降温": climb & cool,
        "前期强势且历史波动≥3.5%": trend & active,
        "前期强势且历史波动≥4.5%": trend & fast,
        "前期强势且历史波动≥3.5%且收缩": trend & active & tight,
        "前期强势且历史波动≥3.5%且量价降温": trend & active & cool,
        "前期两次急涨": hot,
        "前期两次急涨且量价降温": hot & cool,
        "前期两次急涨且缩量回调": hot & dry & pull,
        "前期两次急涨且历史波动≥4.5%": hot & fast,
        "前期涨超50%且历史波动≥3.5%": climb & active,
    }
    return list(masks), np.stack(list(masks.values())) & ok


def freeze(root):
    base = root.parent
    parent = base / "discovery08"
    minute = base / "discovery07"
    daily = base / "discovery06"
    cfg = read(parent / "activation.json")
    if (
        digest(parent / "activation.npz") != cfg["groups"]
        or digest(minute / "activation.json") != cfg["parent"]
        or digest(daily / "panel.npz") != read(daily / "activation.json")["panel"]
    ):
        raise ValueError("inputs")
    hashes = read(minute / "activation.json")["cache"]
    with np.load(parent / "activation.npz") as raw:
        days, symbols, old, groups = (raw[k] for k in ("days", "symbols", "old", "groups"))
    with np.load(daily / "panel.npz") as raw:
        if not np.array_equal(raw["days"], days) or not np.array_equal(raw["symbols"], symbols):
            raise ValueError("alignment")
        bars = raw["data"]
    history = np.full((21, len(symbols)), np.nan)
    packed = []
    counts = []
    for i, day in enumerate(days):
        if i % 200 == 0:
            print(i, day, flush=True)
        date = day.replace("-", "")
        cache = minute / (date + ".npz")
        if digest(cache) != hashes[date]:
            raise ValueError(date)
        history = np.roll(history, -1, axis=0)
        history[-1] = np.nan
        with np.load(cache) as raw:
            history[-1, raw["idx"]] = raw["out"][:, 12]
        eligible, v31 = np.unpackbits(groups[i, [0, 31]], axis=1, count=len(symbols)).astype(bool)
        names, masks = structures(bars[i : i + 62], history, eligible, v31)
        old_mask = np.unpackbits(old[i], count=len(symbols)).astype(bool)
        counts.append([int(eligible.sum()), int(masks[0].sum())])
        packed.append(np.packbits(np.vstack([masks, masks & ~old_mask, masks & old_mask]), axis=1))
    np.savez(root / "activation.npz", days=days, symbols=symbols, groups=packed, old=old)
    write(
        root / "activation.json",
        dict(
            groups=digest(root / "activation.npz"),
            parent=digest(parent / "activation.json"),
            panel=digest(daily / "panel.npz"),
            source=digest(Path(__file__)),
            counts=counts,
            patterns=names,
            criteria=dict(daily=0.2, days=0.8, coverage=0.01),
            block=20,
            seed=13,
            include_g39=True,
            role="diagnostic only",
            description="W00 含全部历史完整股票，W33 排除 G39，W66 仅保留 G39。前 20 天预热。各层重复 32 项检验。",
        ),
    )
