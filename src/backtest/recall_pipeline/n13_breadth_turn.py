"""Trigger on the transition from broad selling to broad buying."""

from pathlib import Path
import numpy as np
from .n13_evaluation import read
from .n13_validation import digest, write


def turns(history):
    if not 1 <= len(history) <= 11:
        raise ValueError("history")
    m, _, _, _, _, _, breadth, volume = history[-1]
    prior = history[:-1]
    washout = (prior[:, 5] >= 0.1).any()
    repeated = (prior[:, 6] <= 0.1).sum() >= 2
    crash = (prior[:, 4] <= -0.15).any()
    rally = (breadth >= 0.9) and (m >= 0.03)
    return {
        "恐慌后强反转": washout and rally,
        "恐慌后放量普涨": washout and breadth >= 0.9 and volume >= 1.2,
        "两次普跌后强反转": repeated and rally,
        "两次普跌后放量普涨": repeated and breadth >= 0.9 and volume >= 1.2,
        "深跌后强反转": crash and rally,
        "深跌后放量普涨": crash and breadth >= 0.9 and volume >= 1.2,
        "恐慌后极强反转": washout and m >= 0.05,
        "深跌后极强反转": crash and m >= 0.05,
        "强反转并放量": rally and volume >= 1.5,
        "两次普跌后极强反转": repeated and m >= 0.05,
    }


def freeze(root, parent):
    cfg = read(parent / "activation.json")
    if digest(parent / "activation.npz") != cfg["groups"]:
        raise ValueError("fingerprint")
    with np.load(parent / "activation.npz") as x:
        market, base, days, symbols, old = (
            x[k] for k in ("market", "groups", "days", "symbols", "old")
        )
    packed = []
    for i in range(len(days)):
        events = turns(market[max(0, i - 10) : i + 1])
        rows = {"全池": base[i, 0]}
        for name, flag in events.items():
            for j, pattern in enumerate(cfg["patterns"][:6]):
                rows[name + "·" + pattern.split("·")[-1]] = base[i, j] * int(flag)
        packed.append(list(rows.values()))
    np.savez(root / "activation.npz", days=days, symbols=symbols, groups=packed, old=old)
    write(
        root / "activation.json",
        dict(
            groups=digest(root / "activation.npz"),
            source=digest(Path(__file__)),
            patterns=list(rows),
            parent=cfg["groups"],
            criteria=cfg["criteria"],
            include_g39=True,
            recall=cfg.get("recall"),
            role="exploratory",
        ),
    )
