"""Build dated R-24 directional relation candidates from PIT daily bars."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .storage import sha256_file, write_csv, write_json


BASELINE = (
    "momentum_60_skip_1",
    "intraday_price_elasticity_ols",
    "r10_trend_band",
    "r22_v03_f010_percentile",
    "r22_v03_f008_reverse",
    "r21_other_months_excluding_same_month",
)
ROUTES = ("conditional_ab", "lift", "itemcf")


def _load_panel(root: Path, days: list[str]):
    frames = []
    for path in sorted((root / "daily_market").glob("*.csv")):
        if path.stem == "000300":
            continue
        frame = pd.read_csv(
            path,
            usecols=("date", "high", "low", "close", "amount", "adj_factor"),
            dtype={"date": str},
        )
        frame["symbol"] = path.stem
        frames.append(frame[frame["date"].isin(days)])
    data = pd.concat(frames, ignore_index=True)
    data = data.sort_values(["symbol", "date"])
    return data


def _events(data: pd.DataFrame, days: list[str]) -> dict[str, list[str]]:
    data["adj_close"] = data["close"] * data["adj_factor"]
    data["r1"] = data.groupby("symbol")["adj_close"].pct_change()
    data["amount_median20"] = data.groupby("symbol")["amount"].transform(
        lambda x: x.shift(1).rolling(20, min_periods=20).median()
    )
    data["amount_ratio"] = data["amount"] / data["amount_median20"]
    data["clv"] = (data["close"] - data["low"]) / (data["high"] - data["low"])
    valid = (
        data["r1"].ge(0.02)
        & data["amount_ratio"].ge(1.5)
        & data["clv"].ge(0.60)
        & data["amount"].gt(0)
    )
    result = {}
    for day, frame in data[valid].groupby("date"):
        ordered = frame.sort_values(["r1", "amount", "symbol"], ascending=[False, False, True])
        result[day] = ordered["symbol"].head(50).tolist()
    return {day: result.get(day, []) for day in days}


def _future_events(events: dict[str, list[str]], days: list[str]):
    index = {day: i for i, day in enumerate(days)}
    followers = {}
    for day in days:
        i = index[day]
        future = set()
        for next_day in days[i + 1 : i + 4]:
            future.update(events[next_day])
        followers[day] = future
    return followers


def build_candidates(data_root: Path, baseline_root: Path, output_root: Path):
    baseline_day_files = sorted((baseline_root / "holdings" / BASELINE[0]).glob("*.csv"))
    days = [path.stem for path in baseline_day_files]
    data = _load_panel(data_root, [f"{day[:4]}-{day[4:6]}-{day[6:]}" for day in days])
    events = _events(data, [f"{day[:4]}-{day[4:6]}-{day[6:]}" for day in days])
    event_days = list(events)
    followers = _future_events(events, event_days)
    train_pairs = defaultdict(lambda: defaultdict(int))
    train_cooccur = defaultdict(int)
    train_count = defaultdict(int)
    outputs = {}

    def add_matured_event(source_day: str) -> None:
        """Add an event only after its full T+1..T+3 window is observable."""
        source_events = events[source_day]
        for source in source_events:
            train_count[source] += 1
            for target in followers[source_day]:
                if source != target:
                    train_pairs[source][target] += 1
        for pos, source in enumerate(source_events):
            for target in source_events[pos + 1 :]:
                train_cooccur[tuple(sorted((source, target)))] += 1

    for i, day in enumerate(event_days):
        current = events[day]
        if i >= 4:
            add_matured_event(event_days[i - 4])
        if i < 60:
            for route in ROUTES:
                path = output_root / "recall" / "holdings" / route / f"{day.replace('-', '')}.csv"
                write_csv(
                    path,
                    (
                        "date",
                        "symbol",
                        "factor",
                        "factor_status",
                        "factor_version",
                        "score",
                        "rank",
                        "side",
                    ),
                    (),
                )
                outputs[f"holdings/{route}/{day.replace('-', '')}.csv"] = sha256_file(path)
            continue
        scores = {route: defaultdict(float) for route in ROUTES}
        trigger_set = set(current)
        total_triggers = max(sum(train_count.values()), 1)
        for a in current:
            for b, count in train_pairs[a].items():
                if b in trigger_set:
                    continue
                conditional = count / max(train_count[a], 1)
                lift = conditional / max(train_count[b] / total_triggers, 1e-9)
                scores["conditional_ab"][b] += conditional
                scores["lift"][b] += lift
            for b in list(train_count):
                if b == a or b in trigger_set:
                    continue
                key = tuple(sorted((a, b)))
                scores["itemcf"][b] += train_cooccur[key] / np.sqrt(
                    max(train_count[a] * train_count[b], 1)
                )
        for route, values in scores.items():
            ranked = sorted(values.items(), key=lambda item: (-item[1], item[0]))[:100]
            path = output_root / "recall" / "holdings" / route / f"{day.replace('-', '')}.csv"
            write_csv(
                path,
                (
                    "date",
                    "symbol",
                    "factor",
                    "factor_status",
                    "factor_version",
                    "score",
                    "rank",
                    "side",
                ),
                (
                    {
                        "date": day,
                        "symbol": symbol,
                        "factor": f"r24_{route}",
                        "factor_status": "exploratory",
                        "factor_version": "0.1.0",
                        "score": score,
                        "rank": rank,
                        "side": "long",
                    }
                    for rank, (symbol, score) in enumerate(ranked, 1)
                ),
            )
            outputs[f"holdings/{route}/{day.replace('-', '')}.csv"] = sha256_file(path)
    write_json(
        output_root / "recall" / "manifest.json",
        {
            "status": "complete",
            "baseline_routes": list(BASELINE),
            "added_routes": [f"r24_{route}" for route in ROUTES],
            "event_rule": {"return_1d": 0.02, "amount_ratio": 1.5, "clv": 0.60, "seed_limit": 50},
            "outputs": outputs,
            "event_days": len(events),
            "nonempty_event_days": sum(bool(v) for v in events.values()),
        },
    )
    return output_root / "recall"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    print(build_candidates(args.data_root, args.baseline_root, args.output_root))


if __name__ == "__main__":
    main()
