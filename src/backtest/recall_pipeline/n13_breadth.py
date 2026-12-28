"""Board and market breadth diagnostics for high-amplitude profiles."""

from pathlib import Path
import numpy as np
from .n13_validation import digest, write
from .n13_evaluation import read
from .n13_relative_path import ranks


@np.errstate(invalid="ignore", divide="ignore")
def breadth(bars, ok, gem, star):
    if len(bars) != 62:
        raise ValueError("62 days required")
    _, hi, lo, c, _, a, f, _ = bars.transpose(2, 0, 1)
    p = c * f
    am = (hi[1:] - lo[1:]) * f[1:] / p[:-1]
    r = p[-1] / p[-2] - 1
    rising = (r[ok] > 0).mean()
    change = np.median(r[ok])
    index5 = np.median(p[-1, ok] / p[-6, ok] - 1)
    masks = {"合格": ok}
    wide = gem | star

    def top(score, pool=wide, k=100):
        ix = np.flatnonzero(ok & pool)
        chosen = np.zeros_like(ok)
        chosen[ix[np.argsort(-score[ix], kind="stable")[:k]]] = True
        return chosen

    swing = am[-21:-1].mean(0)
    x = top(swing)
    for n in [5, 10, 20, 40, 60]:
        values = am[-1 - n : -1]
        masks[f"双创均值{n}"] = top(values.mean(0))
        masks[f"双创中位{n}"] = top(np.median(values, axis=0))
        masks[f"创业板均值{n}"] = top(values.mean(0), gem)
        masks[f"科创板均值{n}"] = top(values.mean(0), star)
    masks["双创20日去两端"] = top(np.sort(am[-21:-1], axis=0)[2:-2].mean(0))
    masks["双创20日低分位"] = top(np.sort(am[-21:-1], axis=0)[4])
    masks["双创20日峰值"] = top(am[-21:-1].max(0))
    masks["双创20日含T"] = top(am[-20:].mean(0))
    for k in [100, 150, 200]:
        hits = top(swing, k=k)
        masks[f"双创{k}"] = hits
        masks[f"双创{k}下跌"] = hits & (r < 0)
        masks[f"双创{k}低于市场"] = hits & (r < change)
        masks[f"双创{k}五日未涨"] = hits & (p[-1] <= p[-6])
        masks[f"双创{k}振幅收缩"] = hits & (am[-1] < swing)
        masks[f"双创{k}成交降温"] = hits & (a[-1] < a[-21:-1].mean(0))
        masks[f"双创{k}排除普涨"] = hits & (rising <= 0.75)
        masks[f"双创{k}排除普跌"] = hits & (rising >= 0.25)
        masks[f"双创{k}排除急涨"] = hits & (change <= 0.015)
        masks[f"双创{k}排除五日过热"] = hits & (index5 <= 0.03)
    rank = ranks(swing, ok & wide)
    for name, raw in [
        ("小额", -a[-21:-1].mean(0)),
        ("大额", a[-21:-1].mean(0)),
        ("低价", -c[-1]),
        ("缩幅", swing - am[-1]),
        ("弱势", -r),
        ("降温", -a[-1] / a[-21:-1].mean(0)),
        ("前期强", p[-2] / p[-62]),
    ]:
        masks["振幅加" + name] = top(4 * rank + ranks(raw, ok & wide))
    if not np.array_equal(masks["双创100"], x):
        raise ValueError("control")
    return list(masks), np.stack(list(masks.values()))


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
    gem = np.array([str(v).startswith(("300", "301")) for v in symbols])
    star = np.array([str(v).startswith(("688", "689")) for v in symbols])
    prev = root.parent / "discovery10"
    if digest(prev / "activation.npz") != read(prev / "activation.json")["groups"]:
        raise ValueError("reference")
    with np.load(prev / "activation.npz") as ref:
        prior = ref["groups"][:, 4]
    packed = []
    counts = []
    if not np.all(symbols[1:] > symbols[:-1]):
        raise ValueError("tie order")
    for i, day in enumerate(days):
        if i % 200 == 0:
            print(i, day, flush=True)
        ok = np.unpackbits(groups[i, 0], count=len(symbols)).astype(bool)
        names, masks = breadth(bars[i : i + 62], ok, gem, star)
        if not np.array_equal(np.packbits(masks[25]), prior[i]):
            raise ValueError("X04")
        counts.append([len(symbols), int(ok.sum())])
        packed.append(np.packbits(masks, axis=1))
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
            description="Y00 为全市场合格组。双创包含创业板、科创板。默认只用 T−1 及更早振幅，每日各自取前 100，事后剔除七路，不补位。Y25 与 X04 完全一致。",
        ),
    )
