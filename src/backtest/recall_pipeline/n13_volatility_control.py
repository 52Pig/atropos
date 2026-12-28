"""Post-hoc within-day historical-volatility control for V31 and V46."""

from pathlib import Path
import numpy as np
import pandas as pd
from .n13_evaluation import read
from .n13_validation import digest, write


def freeze(root):
    parent = root.parent / "discovery08"
    source = parent.parent / "discovery07"
    cfg = read(parent / "activation.json")
    if (
        digest(parent / "activation.npz") != cfg["groups"]
        or digest(source / "activation.json") != cfg["parent"]
    ):
        raise ValueError("parent")
    hashes = read(source / "activation.json")["cache"]
    with np.load(parent / "activation.npz") as raw:
        days, symbols, old, groups = (raw[k] for k in ("days", "symbols", "old", "groups"))
    history = np.full((20, len(symbols)), np.nan)
    packed = []
    for i, day in enumerate(days):
        if i % 250 == 0:
            print(i, day, flush=True)
        selected = np.unpackbits(groups[i, [0, 30, 31, 45, 46]], axis=1, count=len(symbols)).astype(
            bool
        )
        med = np.median(history, axis=0)
        edges = np.arange(12, 33) / 400
        bins = (med >= edges[:-1, None]) & (med < edges[1:, None])
        strata = (selected[1:, None, :] & bins).reshape(80, -1)
        packed.append(np.packbits(np.vstack([selected[0], strata]), axis=1))
        date = day.replace("-", "")
        cache = source / (date + ".npz")
        if digest(cache) != hashes[date]:
            raise ValueError(date)
        history[i % 20] = np.nan
        with np.load(cache) as raw:
            history[i % 20, raw["idx"]] = raw["out"][:, 12]
    np.savez(root / "activation.npz", days=days, symbols=symbols, groups=packed, old=old)
    write(
        root / "activation.json",
        dict(
            groups=digest(root / "activation.npz"),
            source=digest(Path(__file__)),
            parent=cfg["groups"],
            edges=edges.tolist(),
            groups_in_order=[30, 31, 45, 46],
            block=20,
            seed=13,
            role="post hoc",
        ),
    )


def paired(total, selected, hits, positive):
    other = total - selected
    valid = (selected > 0) & (other > 0)
    weight = selected.where(valid, 0)
    count = weight.sum(axis=1)
    expected = (weight * (hits - positive) / other.where(valid)).sum(axis=1)
    delta = (positive.where(valid, 0).sum(axis=1) - expected) / count
    return count, delta


def report(root):
    data = pd.read_csv(root / "daily.csv")
    full = pd.read_csv(root.parent / "discovery08" / "indexed.csv", index_col=0)

    def matrix(col):
        return data.pivot(index="day", columns="group", values=col).iloc[:, 1:]

    n, h = matrix("n"), matrix("hits")

    def subset(table, k):
        return table.iloc[:, k : k + 20].set_axis(range(20), axis=1)

    rng = np.random.default_rng(13)
    ix = (rng.integers(len(n) - 19, size=(10000, 61, 1)) + np.arange(20)).reshape(10000, -1)[
        :, : len(n)
    ]
    rows = []
    for k, key in [(0, "V31"), (40, "V46")]:
        count, delta = paired(subset(n, k), subset(n, k + 20), subset(h, k), subset(h, k + 20))
        delta.to_csv(root / (key + ".csv"))
        years = delta.groupby(delta.index.str[:4]).mean()
        lo, hi = np.quantile(np.nanmean(delta.to_numpy()[ix], axis=1), [0.0125, 0.9875])
        rows.append(
            dict(
                group=key,
                coverage=count.sum() / full.loc[key, "count"],
                days=delta.count(),
                delta_pp=100 * delta.mean(),
                lo_pp=100 * lo,
                hi_pp=100 * hi,
                **(years * 100).to_dict(),
            )
        )
    table = pd.DataFrame(rows)
    print(table.to_string())
    table.to_csv(root / "paired.csv", index=False)
