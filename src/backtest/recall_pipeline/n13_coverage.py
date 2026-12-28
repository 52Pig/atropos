"""Count full-union residuals separately from budget-limited entrants after freeze."""

import os
import time
import pandas as pd
from recall.combine import round_robin_candidates
from .n13_evaluation import read
from .multi_route_metrics import _freeze


def summarize(root, dataset):
    print(os.getpid(), time.ctime(), "residual accounting", flush=True)
    recall = root / "recall"
    manifest = read(recall / "manifest.json")
    if not manifest["candidate_files_frozen_before_labels"]:
        raise ValueError("missing freeze")
    base = manifest["base"]
    routes = manifest["added"]
    frozen, _ = _freeze(recall, base + routes, {})
    aliases = read(dataset / "manifest.json")["symbol_aliases"]
    legacy = (
        pd.read_csv(
            root.parent / "diagnostic" / "residual_targets.csv",
            usecols=["signal_date", "symbol"],
            dtype=str,
        )
        .groupby("signal_date")
        .symbol.agg(set)
    )
    rows = []
    lists = []
    for month in sorted({d[:7] for d in frozen}):
        if month.endswith("01"):
            print(month, time.ctime(), flush=True)
        frame = pd.read_csv(
            dataset / "labels" / (month.replace("-", "") + ".csv"),
            dtype=str,
            usecols=["signal_date", "symbol", "security_id", "label_status", "recall_target"],
        )
        for day, group in frame[frame.label_status.eq("valid")].groupby("signal_date"):
            if day not in frozen:
                continue
            raw = frozen[day]
            ids = {k: [aliases.get(s, s) for s in v] for k, v in raw.items()}
            group = group.assign(key=group.security_id.fillna(group.symbol))
            valid = set(group.key)
            targets = set(group.loc[group.recall_target.str.lower().eq("true"), "key"])
            union = set().union(*(ids[k] for k in base))
            missed = targets - union
            old = set(group.loc[group.symbol.isin(legacy[day]), "key"])
            lists.append(group.loc[group.key.isin(missed), ["signal_date", "symbol", "key"]])
            outside = valid - union
            if not old.issubset(targets):
                raise ValueError(day)
            for name in routes:
                unique = set(ids[name]) & outside
                kept = set(round_robin_candidates(ids, base + [name], 500))
                recovered = unique & kept
                rows.append(
                    dict(
                        day=day,
                        route=name,
                        missed=len(missed),
                        original=len(old),
                        original_overlap=len(old - missed),
                        old_hits=len(old & recovered),
                        unique=len(unique),
                        hits=len(unique & missed),
                        retained=len(recovered),
                        recovered=len(recovered & missed),
                        expected=len(recovered) * len(missed) / len(outside),
                    )
                )
    df = pd.DataFrame(rows)
    out = df.groupby("route").sum(numeric_only=True)
    if not out.original.eq(750034).all() or len(df) != 1207 * len(routes):
        raise ValueError(out)
    pd.concat(lists).rename(columns={"key": "security_id"}).to_csv(
        root / "residual_targets_long.csv", index=False
    )
    df.to_csv(root / "missed_daily.csv", index=False)
    out["precision"] = out.recovered / out.retained
    out["coverage"] = out.recovered / out.missed
    out["lift"] = out.recovered / out.expected
    out.to_csv(root / "missed.csv")
    print(out.to_string(), flush=True)
