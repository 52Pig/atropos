"""Frozen pre-label market shock hypotheses and unconditional controls for N13."""

from pathlib import Path
import numpy as np
from .n13_validation import digest, write
from .n13_evaluation import read


@np.errstate(invalid="ignore", divide="ignore")
def shocks(bars, ok):
    if len(bars) != 62 or not ok.any():
        raise ValueError("62 sessions through T and nonempty universe required")
    _, h, lo, c, _, a, f, _ = bars.transpose(2, 0, 1)
    p = c * f
    r = p[-1] / p[-2] - 1
    five = p[-1] / p[-6] - 1
    ten = p[-1] / p[-11] - 1
    draw = p[-1] / p[-21:-1].max(0) - 1
    amp = ((h[-21:-1] - lo[-21:-1]) * f[-21:-1] / p[-22:-2]).mean(0)

    def med(v):
        return np.median(v[ok])

    def top(v):
        idx = np.flatnonzero(ok)
        row = np.zeros_like(ok)
        row[idx[np.argsort(-v[idx], kind="stable")[:100]]] = True
        return row

    m = med(r)
    down = med(five)
    prior = med(p[-2] / p[-7] - 1)
    panic = (r[ok] <= -0.09).mean()
    broad = (r[ok] > 0).mean()
    burst = a[-1, ok].sum() / a[-21:-1, ok].sum() * 20
    events = {
        "全日": True,
        "市场单日跌至少4%": m <= -0.04,
        "市场五日跌至少8%": down <= -0.08,
        "市场五日跌至少12%": down <= -0.12,
        "市场十日跌至少12%": med(ten) <= -0.12,
        "市场回撤至少20%": med(draw) <= -0.2,
        "一成个股跌至少9%": panic >= 0.1,
        "两成个股跌至少9%": panic >= 0.2,
        "五日跌8%后翻红": (prior <= -0.08) & (m > 0),
        "五日跌8%后止跌": (prior <= -0.08) & (m >= -0.01),
        "五日跌8%后普涨": (prior <= -0.08) & (broad >= 0.8),
        "九成上涨且放量五成": (broad >= 0.9) & (burst >= 1.5),
        "市场涨3%且放量五成": (m >= 0.03) & (burst >= 1.5),
        "市场涨2%且九成上涨": (m >= 0.02) & (broad >= 0.9),
        "五日涨5%且放量五成": (down >= 0.05) & (burst >= 1.5),
        "市场五日跌5%且当日跌2%": (down <= -0.05) & (m <= -0.02),
    }
    samples = {
        "全部": ok,
        "五日未涨": five <= 0,
        "回撤15%": draw <= -0.15,
        "振幅前100": top(amp),
        "五日超跌前100": top(-five),
        "成交额前100": top(a[-1]),
    }
    rows = {
        event + "·" + name: ok & flag & mask
        for event, flag in events.items()
        for name, mask in samples.items()
    }
    return (
        list(rows),
        np.stack(list(rows.values())),
        [m, down, prior, med(ten), med(draw), panic, broad, burst],
    )


def freeze(root):
    daily = root.parent / "discovery06"
    cfg = read(daily / "activation.json")
    if (
        digest(daily / "panel.npz") != cfg["panel"]
        or digest(daily / "activation.npz") != cfg["groups"]
    ):
        raise ValueError("digest")
    with np.load(daily / "activation.npz") as raw:
        days, symbols, old, groups = (raw[k] for k in ("days", "symbols", "old", "groups"))
    with np.load(daily / "panel.npz") as raw:
        if not np.array_equal(raw["days"], days) or not np.array_equal(raw["symbols"], symbols):
            raise ValueError("alignment")
        bars = raw["data"]
    if not np.all(symbols[1:] > symbols[:-1]):
        raise ValueError("tie order")
    packed = []
    market = []
    for i, day in enumerate(days):
        if i % 300 == 0:
            print(i, day, flush=True)
        ok = np.unpackbits(groups[i, 0], count=len(symbols)).astype(bool)
        names, flags, state = shocks(bars[i : i + 62], ok)
        market.append(state)
        packed.append(np.packbits(flags, axis=1))
    np.savez(
        root / "activation.npz", days=days, symbols=symbols, groups=packed, old=old, market=market
    )
    write(
        root / "activation.json",
        dict(
            groups=digest(root / "activation.npz"),
            parent=cfg["groups"],
            panel=cfg["panel"],
            source=digest(Path(__file__)),
            patterns=names,
            criteria=dict(daily=0.5, days=0.8, coverage=0.01),
            block=20,
            seed=13,
            include_g39=True,
            role="diagnostic only",
        ),
    )
