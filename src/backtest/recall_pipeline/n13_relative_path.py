"""Same-session rank profiles, independent of route outputs and labels."""

from pathlib import Path
import numpy as np
from .n13_validation import digest, write
from .n13_evaluation import read


def ranks(x, ok):
    ix = np.flatnonzero(ok)
    out = np.zeros(len(x))
    if len(ix):
        ordered = np.sort(x[ix])
        out[ix] = (ordered.searchsorted(x[ix]) + ordered.searchsorted(x[ix], side="right")) / (
            2 * len(ix)
        )
    return out


@np.errstate(invalid="ignore", divide="ignore")
def paths(bars, ok, wide):
    if len(bars) != 62:
        raise ValueError("62 days")
    _, hi, lo, c, _, a, f, _ = bars.transpose(2, 0, 1)
    price = c * f
    ret = price[1:] / price[:-1] - 1

    def rank(v):
        return ranks(v, ok)

    amplitude = (hi[1:] - lo[1:]) * f[1:] / price[:-1]
    swing = rank(amplitude[-21:-1].mean(0))
    volatility = rank(ret[-21:-1].std(0))
    upper = rank(np.maximum(ret[-21:-1], 0).std(0))
    peak = rank(price[-21:-1].max(0) / price[-62])
    leader = rank(price[-6] / price[-62])
    reversal = rank(price[-6] / price[-1])
    decline = rank(price[-2] / price[-1])
    shrink = rank(amplitude[-21:-1].mean(0) / (amplitude[-1] + 0.00001))
    quiet = rank(a[-21:-1].mean(0) / a[-1])
    spread = rank((hi[-21:-1] * f[-21:-1]).max(0) / (lo[-21:-1] * f[-21:-1]).min(0))
    base = swing + volatility
    scores = {
        "历史振幅": swing,
        "历史波动": volatility,
        "上行波动": upper,
        "前强后弱": leader + reversal,
        "振幅波动": base,
        "振幅收缩": swing + shrink,
        "振幅与单日回落": swing + decline,
        "振幅与五日回落": swing + reversal,
        "上行波动与回落": upper + reversal,
        "强势高波动": base + leader,
        "峰值与波动": base + peak,
        "波动与回落": base + reversal,
        "量价降温": base + shrink + quiet,
        "冲高回落": base + peak + reversal,
        "强势回调": base + leader + reversal,
        "回调收缩": base + reversal + shrink,
        "回调缩量": base + reversal + quiet,
        "高位降温": base + leader + quiet + shrink,
        "高位当日回落": base + peak + decline,
        "持续宽幅": swing + spread + volatility,
        "宽幅上行后回调": swing + spread + upper + reversal,
        "波动优先回调": 2 * base + reversal,
        "前强缩量回落": base + leader + quiet + reversal,
    }
    masks = [ok]
    names = ["全部合格"]
    for key, score in scores.items():
        order = np.flatnonzero(ok)
        order = order[np.argsort(-score[order], kind="stable")]
        for k in (50, 100, 200):
            chosen = np.zeros(len(ok), bool)
            chosen[order[:k]] = True
            names.append(key + str(k))
            masks.append(chosen)
        for label, board in [("双创", wide)]:
            chosen = np.zeros(len(ok), bool)
            chosen[order[board[order]][:100]] = True
            names.append(key + label + "100")
            masks.append(chosen)
    return names, np.stack(masks)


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
    wide = np.array([str(s).startswith(("300", "301", "688", "689")) for s in symbols])
    packed = []
    counts = []
    if not np.all(symbols[1:] > symbols[:-1]):
        raise ValueError("tie order")
    for i, day in enumerate(days):
        if i % 200 == 0:
            print(i, day, flush=True)
        ok = np.unpackbits(groups[i, 0], count=len(symbols)).astype(bool)
        names, masks = paths(bars[i : i + 62], ok, wide)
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
            description="X00 为日线完整组。先按当日合格池计算各分项百分位，固定取前 50、100、200 和双创前 100。再剔除七路，不补位。",
        ),
    )
