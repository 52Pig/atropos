"""Exploratory 60-session activation profiles, separate from published holdings."""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from .n13_evaluation import read
from .n13_validation import digest, write
from .multi_route_metrics import _freeze


@np.errstate(invalid="ignore", divide="ignore")
def activation(window, status):
    """62 consecutive bars through close T, allowing 60 prior returns."""
    if len(window) != 62:
        raise ValueError("need exactly 62 sessions")
    op, high, low, close, vol, amount, factor, _ = window.transpose(2, 0, 1)
    price = close * factor
    valid = status & ((price > 0) & (vol > 0) & (amount > 0) & np.isfinite(window).all(axis=2)).all(
        axis=0
    )
    r = price[1:] / price[:-1] - 1
    today = r[-1]
    m = np.median(today[valid]) if valid.any() else np.nan
    quiet = r[-21:-1].std(axis=0, ddof=1) < 0.02
    calm = r[:-1].std(axis=0, ddof=1) < 0.02
    flat = (price[-21:-1].max(axis=0) / price[-21:-1].min(axis=0) - 1) < 0.1
    prior = amount[-21:-1].mean(axis=0)
    dry = prior < 0.7 * amount[-61:-21].mean(axis=0)
    ratio = amount[-1] / prior
    burst = ratio >= 2
    firm = (today >= 0.02) & ((close[-1] - low[-1]) > 0.7 * (high[-1] - low[-1]))
    breakout = price[-1] > price[-21:-1].max(axis=0)
    cross = (price[-2] <= price[-61:-1].mean(axis=0)) & (price[-1] > price[-60:].mean(axis=0))
    rising = (amount[-1] > amount[-2]) & (amount[-2] > amount[-3]) & (ratio >= 1.3)
    small = (today > 0) & (today <= 0.02)
    reverse = (m < -0.01) & (today > 0)
    relative = (today - m) > 0.02
    trend = price[-2] > price[-62] * 1.1
    dip = price[-1] < price[-6] * 0.95
    mid = ~quiet & (r[-21:-1].std(axis=0, ddof=1) < 0.035)
    fade = (today < 0) & (close[-1] > op[-1]) & (close[-1] > low[-1] + 0.6 * (high[-1] - low[-1]))
    tight = r[-6:-1].std(axis=0, ddof=1) < 0.012
    under = price[-2] < price[-62] * 0.9
    strong = price[-2] > price[-62] * 1.3
    extreme = price[-2] > price[-62] * 1.5
    core = mid & trend
    surge = r[:-1].max(axis=0) >= 0.09
    path = (price[-2] / price[-22] - 1) > (price[-22] / price[-42] - 1)
    below = price[-1] <= price[-6]
    masks = [
        quiet,
        quiet & firm,
        quiet & burst,
        quiet & firm & burst,
        quiet & breakout,
        calm & firm,
        flat & burst,
        flat & breakout,
        quiet & cross,
        quiet & rising & small,
        dry,
        dry & burst,
        dry & firm,
        dry & burst & firm,
        dry & burst & small,
        dry & rising,
        dry & cross,
        dry & breakout,
        dry & trend,
        dry & dip,
        reverse,
        reverse & burst,
        relative & firm,
        relative & quiet,
        relative & mid,
        (m < -0.01) & (today > m) & (today <= 0),
        fade,
        fade & mid,
        mid & firm,
        mid & dip,
        mid & trend,
        mid & trend & dip,
        mid & tight,
        mid & tight & firm,
        mid & burst & small,
        mid & under,
        mid & under & firm,
        mid & under & dip,
        mid & cross,
        mid & rising,
        (m < -0.01) & mid & dip,
        (m >= -0.01) & mid & dip,
        mid & trend & dry,
        mid & trend & small,
        mid & trend & (price[-1] <= price[-6]),
        mid & trend & (price[-1] > price[-6]),
        core & ~dry,
        core & ~strong,
        mid & strong & ~extreme,
        mid & extreme,
        core & surge,
        core & ~surge,
        core & path,
        core & ~path,
        mid & strong & below,
        mid & strong & ~below,
        mid & extreme & below,
        mid & extreme & ~below,
        core & (prior >= 2e7) & (prior < 1e8),
        core & (prior >= 1e8),
        core & (prior < 2e7),
        mid & ~trend,
        mid & strong,
        mid & strong & surge,
        mid & strong & ~surge,
        mid & strong & dry,
        mid & strong & ~dry,
    ]
    return np.stack(masks) & valid, valid


def freeze(root):
    print(os.getpid(), time.ctime(), "freeze")
    with np.load(root / "panel.npz") as raw:
        bars, status, days, symbols = (raw[k] for k in ("data", "status", "days", "symbols"))
    old = root.parent / "discovery04"
    if digest(old / "groups.npz") != read(old / "profiles.json")["groups"]:
        raise ValueError("old profiles")
    with np.load(old / "groups.npz") as raw:
        if not np.array_equal(raw["days"], days) or not np.array_equal(raw["symbols"], symbols):
            raise ValueError("unaligned")
        prev = raw["groups"][:, :3]
    if np.any((prev[:, 0] | prev[:, 1]) & ~prev[:, 2]):
        raise ValueError("non-nested")
    packed = []
    for i, state in enumerate(status):
        if i % 250 == 0:
            print(i, time.ctime())
        masks, ok = activation(bars[i : i + 62], state)
        packed.append(np.packbits(np.vstack([ok, masks]), axis=1))
    np.savez(root / "activation.npz", days=days, symbols=symbols, groups=packed, old=prev[:, 2])
    write(
        root / "activation.json",
        dict(
            groups=digest(root / "activation.npz"),
            source=digest(Path(__file__)),
            panel=digest(root / "panel.npz"),
            prior=digest(old / "groups.npz"),
            criteria=dict(daily=0.20, days=0.8, coverage=0.01),
            role="diagnosis only, no holdings",
            block=20,
            seed=13,
        ),
    )


def evaluate(root, dataset, prefix="A", *, replay=None):
    print(os.getpid(), time.ctime(), "post-freeze evaluation")
    cfg = read(root / "activation.json")
    if cfg["groups"] != digest(root / "activation.npz"):
        raise ValueError("digest")
    with np.load(root / "activation.npz") as raw:
        days, symbols, groups, old = (raw[k] for k in ("days", "symbols", "groups", "old"))
    include_old = cfg.get("include_g39", False)
    denominator = 767202 if include_old else 581137
    aliases = read(dataset / "manifest.json")["symbol_aliases"]
    ids = np.array([aliases.get(s, s) for s in symbols])
    if len(set(ids)) != len(ids):
        raise ValueError("security alias collision")
    recall = root.parent / "trial02" / "recall"
    base = read(recall / "manifest.json")["base"]
    if replay is not None:
        manifest = read(replay / "manifest.json")
        if (
            not include_old
            or digest(replay / "manifest.json") != cfg["recall"]
            or manifest["baseline_routes"] + manifest["added_routes"] != base
        ):
            raise ValueError("historical route mismatch")
        recall = replay
    frozen, _ = _freeze(recall, base, aliases)
    rows = []
    for month in sorted({d[:7] for d in days}):
        if month.endswith("01"):
            print(month, time.ctime())
        f = pd.read_csv(
            dataset / "labels" / (month.replace("-", "") + ".csv"),
            dtype=str,
            usecols=["signal_date", "security_id", "symbol", "recall_target", "label_status"],
        )
        for day, g in f[f.label_status.eq("valid")].groupby("signal_date"):
            if day not in frozen or day not in days:
                continue
            idx = days.searchsorted(day)
            code = g.security_id.fillna(g.symbol)
            targets = set(code[g.recall_target.str.lower().eq("true")])
            outside = set(code) - set().union(*(frozen[day][k] for k in base))
            new = (
                outside
                if include_old
                else outside - set(ids[np.unpackbits(old[idx], count=len(ids)).astype(bool)])
            )
            valid = np.array([s in new for s in ids])
            hit = np.array([s in targets for s in ids]) & valid
            masks = np.unpackbits(groups[idx], axis=1, count=len(ids)).astype(bool)
            n = masks[:, valid].sum(axis=1)
            h = masks[:, hit].sum(axis=1)
            for j, (size, hits) in enumerate(zip(n, h)):
                rows.append(
                    (
                        day,
                        f"{prefix}{j:02}",
                        size,
                        hits,
                        size * h[0] / n[0] if n[0] else 0,
                        len(new & targets),
                        len(outside & targets),
                    )
                )
    d = pd.DataFrame(rows, columns="day group n hits expected new_targets missed".split())
    check = d[d.group.eq(prefix + "00")]
    missed = 767202
    if replay is not None:
        if len(days) != 1213 or not np.array_equal(check.day.to_numpy(), days):
            raise ValueError("historical dates")
        missed = denominator = int(check.missed.sum())
    if (
        len(check) != len(days)
        or (replay is None and len(days) != 1207)
        or check.new_targets.sum() != denominator
        or check.missed.sum() != missed
    ):
        raise ValueError(check.sum())
    d.to_csv(root / "daily.csv", index=False)
    out = []
    rng = np.random.default_rng(13)
    ix = (rng.integers(len(days) - 19, size=(2000, 61, 1)) + np.arange(20)).reshape(2000, -1)[
        :, : len(days)
    ]
    for key, b in d.groupby("group"):
        by = b.groupby(b.day.str[:4]).sum(numeric_only=True)
        advantage = (b.hits - b.expected).to_numpy()
        lo, hi = np.quantile(advantage[ix].mean(axis=1), [0.025, 0.975])
        out.append(
            dict(
                group=key,
                count=b.n.sum(),
                hits=b.hits.sum(),
                daily=(b.hits / b.n).mean(),
                precision=b.hits.sum() / b.n.sum() if b.n.sum() else np.nan,
                coverage=b.hits.sum() / missed,
                remaining_share=b.hits.sum() / denominator,
                days=b.n.gt(0).mean(),
                lift=b.hits.sum() / b.expected.sum() if b.expected.sum() else np.nan,
                worst=(by.hits / by.expected).min(),
                extra=advantage.mean(),
                lower=lo,
                upper=hi,
            )
        )
    pd.DataFrame(out).to_csv(root / "summary.csv", index=False)
    print("done", time.ctime())
