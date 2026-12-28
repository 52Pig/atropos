"""Evaluate frozen diagnostic groups against the seven-route long-only union."""

import os
import time
import numpy as np
import pandas as pd
from .multi_route_metrics import _freeze
from .n13_validation import digest
from .n13_evaluation import read
from recall.combine import round_robin_candidates


def report(root, dataset):
    print(os.getpid(), time.ctime(), "report")
    run = root.parent / "trial02"
    if digest(root / "groups.npz") != read(root / "profiles.json")["groups"]:
        raise ValueError("groups")
    with np.load(root / "groups.npz") as z:
        groups, names, days, symbols = (z[k] for k in ("groups", "names", "days", "symbols"))
    names = list(names) + ["P44", "P45"]
    aliases = read(dataset / "manifest.json")["symbol_aliases"]
    ids = [aliases.get(s, s) for s in symbols]
    base = read(run / "recall/manifest.json")["base"]
    added = "n13_g26_100"
    frozen, _ = _freeze(run / "recall", base + [added], aliases)
    rows = []
    checks = []
    for month in sorted({d[:7] for d in days}):
        if month.endswith("01"):
            print(month, time.ctime())
        f = pd.read_csv(
            dataset / "labels" / (month.replace("-", "") + ".csv"),
            usecols=["signal_date", "security_id", "symbol", "recall_target", "label_status"],
            dtype=str,
        )
        for day, g in f[f.label_status.eq("valid")].groupby("signal_date"):
            if day not in frozen:
                continue
            i = int(days.searchsorted(day))
            masks = np.unpackbits(groups[i], axis=1, count=len(ids)).astype(bool)
            # Split P36 by the existing G26 definition only for overlap attribution.
            middle = masks[names.index("P36")]
            masks = np.vstack([masks, middle & masks[0], middle & ~masks[0]])
            code = g.security_id.fillna(g.symbol)
            target = set(code[g.recall_target.str.lower().eq("true")])
            routes = frozen[day]
            union = set().union(*(routes[k] for k in base))
            outside = set(code) - union
            missed = target - union
            ok = np.array([s in outside for s in ids])
            hit = np.array([s in missed for s in ids])
            counts = masks[:, ok].sum(axis=1)
            hits = masks[:, hit].sum(axis=1)
            if len(ids) != len(set(ids)):
                for j, mask in enumerate(masks):
                    members = set(np.asarray(ids)[mask])
                    counts[j] = len(members & outside)
                    hits[j] = len(members & missed)
            for k, n, h in zip(names, counts, hits):
                rows.append((day, k, n, h, n * len(missed) / len(outside), len(missed)))
            top = set(routes[added]) & outside
            kept = top & set(round_robin_candidates(routes, base + [added], 500))
            if not top.issubset(set(np.asarray(ids)[masks[0]])):
                raise ValueError(day)
            checks.append(
                (
                    day,
                    counts[0],
                    hits[0],
                    len(top),
                    len(top & missed),
                    len(kept),
                    len(kept & missed),
                    len(missed) / len(outside),
                )
            )
    d = pd.DataFrame(rows, columns="day group n h expected missed".split())
    checks = pd.DataFrame(checks, columns="day n h top top_hits kept kept_hits pool".split())
    if checks.kept_hits.sum() != 8200 or not d.groupby("group").missed.sum().eq(767202).all():
        raise ValueError("mismatch")
    checks.to_csv(root / "g26.csv", index=False)
    d.to_csv(root / "daily.csv", index=False)
    out = []
    rng = np.random.default_rng(13)
    ix = (rng.integers(0, len(days) - 19, (2000, 61, 1)) + np.arange(20)).reshape(2000, -1)[
        :, : len(days)
    ]
    for k, b in d.groupby("group"):
        year = b.groupby(b.day.str[:4]).sum(numeric_only=True)
        diff = (b.h - b.expected).to_numpy()
        lower, upper = np.quantile(diff[ix].mean(axis=1), [0.025, 0.975])
        out.append(
            dict(
                group=k,
                n=b.n.sum(),
                hits=b.h.sum(),
                precision=b.h.sum() / b.n.sum(),
                daily=(b.h / b.n).mean(),
                coverage=b.h.sum() / 767202,
                expected=b.expected.sum() / b.n.sum(),
                lift=b.h.sum() / b.expected.sum(),
                days=(b.n > 0).mean(),
                min_year_lift=(year.h / year.expected).min(),
                extra=diff.mean(),
                lower=lower,
                upper=upper,
            )
        )
    pd.DataFrame(out).to_csv(root / "summary.csv", index=False)
    print(time.ctime(), "complete")


def density_summary(root):
    """Use contemporaneous, pre-ranking G26 counts for attribution, never to refill."""
    run = root.parent / "trial02"
    counts = pd.read_csv(run / "coverage.csv").set_index("date").g26
    bins = pd.cut(
        counts,
        [-1, 99, 199, 399, 799, float("inf")],
        labels=["0-99", "100-199", "200-399", "400-799", "800+"],
    )
    df = pd.read_csv(root / "g26.csv").set_index("day")
    merged = pd.read_csv(run / "report.csv", low_memory=False)
    route = merged[merged.combination.eq("baseline_plus_n13_g26_100")].set_index("date")
    if not df.index.equals(counts.index) or not df.index.equals(route.index):
        raise ValueError("dates")
    df["net"] = route.net_hits
    df["expected"] = df.pool * df.kept
    df["year"] = df.index.str[:4]
    df["bucket"] = bins
    df["days"] = 1
    for keys, name in [(["bucket"], "density"), (["year", "bucket"], "density_annual")]:
        s = df.groupby(keys, observed=True).sum(numeric_only=True)
        s["precision"] = s.h / s.n
        s["kept_precision"] = s.kept_hits / s.kept
        s["control"] = s.expected / s.kept
        s["lift"] = s.kept_hits / s.expected
        s.to_csv(root / (name + ".csv"))
    print("reweighted", ((df.h / df.n) * df.kept).sum() / df.kept.sum())


def paired(root):
    """Compare disjoint slices on common days, preserving empty dates in block sampling."""
    daily = pd.read_csv(root / "daily.csv")
    count = pd.read_csv(root.parent / "trial02" / "coverage.csv").set_index("date").g26
    wide = daily.pivot(index="day", columns="group", values=["n", "h"])
    rate = wide.h / wide.n.replace(0, np.nan)
    if not count.index.equals(rate.index):
        raise ValueError("calendar mismatch")
    results = []
    rng = np.random.default_rng(13)
    ix = (rng.integers(0, len(rate) - 19, (2000, 61, 1)) + np.arange(20)).reshape(2000, -1)[
        :, : len(rate)
    ]
    for a, b in [
        ("P36", "P37"),
        ("P40", "P41"),
        ("P31", "P32"),
        ("P33", "P34"),
        ("P21", "P22"),
        ("P38", "P39"),
        ("P06", "P07"),
    ]:
        for scope, mask in [("all", count >= 0), ("below800", count < 800)]:
            x = (rate[a] - rate[b]).where(mask)
            annual = x.groupby(x.index.str[:4]).mean()
            lo, hi = np.nanquantile(np.nanmean(x.to_numpy()[ix], axis=1), [0.025, 0.975])
            results.append(
                dict(
                    a=a,
                    b=b,
                    scope=scope,
                    days=x.count(),
                    left=rate[a][x.notna()].mean(),
                    right=rate[b][x.notna()].mean(),
                    delta=x.mean(),
                    lower=lo,
                    upper=hi,
                    **annual.to_dict(),
                )
            )
    pd.DataFrame(results).to_csv(root / "paired.csv", index=False)


def activation_pairs(root):
    """Exploratory paired differences. Resample all dates to retain empty-day gaps."""
    d = pd.read_csv(root / "daily.csv")
    wide = d.pivot(index="day", columns="group", values=["hits", "n"])
    rate = wide.hits / wide.n.replace(0, np.nan)
    pairs = [
        (31, 62),
        (43, 47),
        (45, 46),
        (49, 48),
        (50, 49),
        (51, 52),
        (53, 54),
        (55, 56),
        (57, 58),
        (59, 60),
        (63, 48),
        (64, 65),
        (66, 67),
    ]
    rng = np.random.default_rng(13)
    rows = []
    for a, b in pairs:
        left, right = f"A{a:02}", f"A{b:02}"
        diff = rate[left] - rate[right]
        annual = diff.groupby(diff.index.str[:4]).mean()
        samples = []
        for _ in range(20):
            ix = (rng.integers(len(rate) - 19, size=(500, 61, 1)) + np.arange(20)).reshape(500, -1)[
                :, : len(rate)
            ]
            samples.extend(np.nanmean(diff.to_numpy()[ix], axis=1))
        tail = 0.025 / len(pairs)
        lo, hi = np.quantile(samples, [tail, 1 - tail])
        rows.append(
            dict(
                left=left,
                right=right,
                days=diff.count(),
                delta=diff.mean(),
                lower=lo,
                upper=hi,
                **annual.to_dict(),
            )
        )
    pd.DataFrame(rows).to_csv(root / "paired.csv", index=False)
