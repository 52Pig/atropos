"""Market state from snapshots through T, with no outcome inputs."""

from pathlib import Path
import numpy as np
from .n13_evaluation import read
from .n13_validation import digest, write


def gates(x):
    if len(x) != 61 or not np.isfinite(x).all():
        raise ValueError("need 61 complete dates")
    result = {"参照": True}
    for j, name in enumerate(
        ("振幅", "双创振幅", "双创尾部振幅", "横截面离散", "成交额", "双创成交额", "涨幅超5%")
    ):
        s = x[:, j]
        for n in (1, 5, 20):
            prior = np.convolve(s[:-1], np.ones(n) / n, mode="valid")
            result[name + str(n)] = s[-n:].mean() >= np.quantile(prior, 0.15)
    return list(result), np.array(list(result.values()))


@np.errstate(invalid="ignore", divide="ignore")
def snapshot(pair, use, board):
    if len(pair) != 2:
        raise ValueError("pair")
    _, hi, lo, c, _, a, f, _ = pair.transpose(2, 0, 1)
    p = c * f
    r = p[1] / p[0] - 1
    amp = (hi[1] - lo[1]) * f[1] / p[0]
    ok = use & np.isfinite(amp + r + a[1]) & (a[1] > 0) & (p[0] > 0)
    w = board & ok
    return [
        np.median(amp[ok]),
        np.median(amp[w]),
        np.quantile(amp[w], 0.9),
        np.std(r[ok]),
        a[1, ok].sum(),
        a[1, w].sum(),
        (r[ok] > 0.05).mean(),
    ]


def recovery(x):
    _, state = gates(x)
    active = state[6]
    amp = x[:, 1]
    amount = x[:, 5]
    flags = {
        "放开全部日期": True,
        "双创振幅活跃": active,
        "当日振幅回升": active or amp[-1] >= amp[-21:-1].mean(),
        "五日振幅回升": active or amp[-5:].mean() >= amp[-25:-5].mean(),
        "当日成交回升": active or amount[-1] >= amount[-21:-1].mean(),
        "五日成交回升": active or amount[-5:].mean() >= amount[-25:-5].mean(),
        "振幅或成交回升": active
        or amp[-5:].mean() >= amp[-25:-5].mean()
        or amount[-5:].mean() >= amount[-25:-5].mean(),
        "五日振幅未同步低迷": active or state[5],
        "五日成交未同步低迷": active or state[17],
        "全市场未同步低迷": active or state[3],
        "二十日成交未同步低迷": active or state[18],
        "尾部振幅未同步低迷": active or state[9],
    }
    return list(flags), np.array(list(flags.values()))


def freeze(root, *, recover=False):
    daily = root.parent / "discovery06"
    parent = root.parent / "discovery11"
    cfg = read(daily / "activation.json")
    if (
        digest(daily / "panel.npz") != cfg["panel"]
        or digest(parent / "activation.npz") != read(parent / "activation.json")["groups"]
    ):
        raise ValueError("digest")
    with np.load(parent / "activation.npz") as raw:
        days, symbols, old, groups = (raw[k] for k in ("days", "symbols", "old", "groups"))
    with np.load(daily / "panel.npz") as raw:
        if not np.array_equal(raw["days"], days) or not np.array_equal(raw["symbols"], symbols):
            raise ValueError("alignment")
        bars = raw["data"]
    board = np.array([str(s).startswith(("300", "301", "688", "689")) for s in symbols])
    ids = [10, 14, 16, 47, 45, 18, 22, 59] if recover else [10, 14, 16, 47]
    history = []
    packed = []
    counts = []
    for i in range(len(days) + 60):
        if i % 300 == 0:
            print("snapshot", i, flush=True)
        history.append(snapshot(bars[i : i + 2], np.ones(len(symbols), bool), board))
        if i < 60:
            continue
        j = i - 60
        names, keep = (recovery if recover else gates)(np.array(history[-61:]))
        masks = groups[j, ids]
        packed.append(
            np.vstack(
                [
                    groups[j, 0],
                    (masks[:, None, :] * keep[None, :, None]).reshape(-1, masks.shape[-1]),
                ]
            )
        )
        counts.append([len(symbols), int(np.unpackbits(groups[j, 0]).sum())])
    np.savez(root / "activation.npz", days=days, symbols=symbols, groups=packed, old=old)
    write(
        root / "activation.json",
        dict(
            groups=digest(root / "activation.npz"),
            parent=digest(parent / "activation.npz"),
            panel=cfg["panel"],
            source=digest(Path(__file__)),
            counts=counts,
            patterns=["合格"] + [f"Y{k} {name}" for k in ids for name in names],
            criteria=dict(daily=0.2, days=0.8, coverage=0.01),
            block=20,
            seed=13,
            include_g39=True,
            role="diagnostic only",
            description="按 Y10、14、16、47、45、18、22、59 顺序各 12 组。双创振幅活跃或满足短期恢复条件时保留，未补位。仅探索。"
            if recover
            else "Z01、Z23、Z45、Z67 来自 Y10、Y14、Y16、Y47。仅当市场指标最近 N 日均值达到前 60 日内同长度均值的第 15 百分位时保留。市场开关只改变日期，对照精度应看同日全池。",
        ),
    )
