"""Expansion sensitivity, using the two frozen recovery masks before outcomes."""

from pathlib import Path
import numpy as np
from .n13_validation import digest, write
from .n13_evaluation import read


@np.errstate(invalid="ignore", divide="ignore")
def scale(bars, ok, star, gem):
    if len(bars) != 41:
        raise ValueError("40 completed amplitudes")
    _, hi, lo, c, _, _, f, _ = bars.transpose(2, 0, 1)
    am = (hi[1:] - lo[1:]) * f[1:] / (c[:-1] * f[:-1])
    mean = am.mean(0)
    med = np.median(am[-20:], axis=0)

    def order(x, board):
        idx = np.flatnonzero(ok & board)
        return idx[np.argsort(-x[idx], kind="stable")]

    tech = order(mean, star)
    growth = order(med, gem)
    both = order(med, gem | star)
    masks = {}
    for k in (100, 150, 200, 250, 300, 400, 500):
        for name, idx in [
            ("科创", tech[:k]),
            ("双创", both[:k]),
            ("均分", np.r_[tech[: k // 2], growth[: k // 2]]),
            ("科创优先", np.r_[tech[:100], growth[: k - 100]]),
        ]:
            row = np.zeros_like(ok)
            row[idx] = True
            masks[name + str(k)] = row
    return list(masks), np.stack(list(masks.values()))


def freeze(root):
    daily = root.parent / "discovery06"
    parent = root.parent / "discovery13"
    cfg = read(parent / "activation.json")
    if (
        digest(daily / "panel.npz") != cfg["panel"]
        or digest(parent / "activation.npz") != cfg["groups"]
    ):
        raise ValueError("inputs")
    with np.load(parent / "activation.npz") as raw:
        days, symbols, old, groups = (raw[k] for k in ("days", "symbols", "old", "groups"))
    with np.load(daily / "panel.npz") as raw:
        if not np.array_equal(raw["days"], days) or not np.array_equal(raw["symbols"], symbols):
            raise ValueError("alignment")
        bars = raw["data"]
    gem = np.array([str(s).startswith(("300", "301")) for s in symbols])
    star = np.array([str(s).startswith(("688", "689")) for s in symbols])
    counts = []
    packed = []
    for i, day in enumerate(days):
        if i % 300 == 0:
            print(i, day, flush=True)
        ok = np.unpackbits(groups[i, 0], count=len(symbols)).astype(bool)
        keys, flags = scale(bars[i + 20 : i + 61], ok, star, gem)
        if not np.array_equal(np.packbits(flags[:2], axis=1), groups[i, [25, 1]]):
            raise ValueError("R25/R01 mismatch")
        stack = [ok]
        names = ["全池"]
        for key, ix in [("全天", 25), ("成交", 30), ("量或幅", 31)]:
            if groups[i, ix].any() and not np.array_equal(groups[i, ix], groups[i, 25]):
                raise ValueError("partial")
            stack.extend(flags & groups[i, ix].any())
            names.extend([key + n for n in keys])
        counts.append([len(symbols), int(ok.sum())])
        packed.append(np.packbits(stack, axis=1))
    np.savez(root / "activation.npz", days=days, symbols=symbols, groups=packed, old=old)
    write(
        root / "activation.json",
        dict(
            groups=digest(root / "activation.npz"),
            parent=cfg["groups"],
            panel=cfg["panel"],
            source=digest(Path(__file__)),
            counts=counts,
            patterns=names,
            criteria=dict(daily=0.2, days=0.8, coverage=0.01),
            block=20,
            seed=13,
            include_g39=True,
            role="diagnostic only",
            description="科创按前 40 日振幅均值，双创及创业板按前 20 日中位数，均分为两板各半，科创优先固定科创 100 其余创业板。全天、成交、量或幅分别沿用 R25、R30、R31 日期掩码。",
        ),
    )
