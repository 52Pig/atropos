"""After-close group signals and quarterly Word2Vec retrieval for R-24."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .base import Factor
from .recall_r24_word2vec import R24Word2Vec, _adjusted_close, _sha256


ROUTES = {
    "industry_diffusion",
    "strength_divergence",
    "trading_structure",
    "industry_diffusion_acceleration",
    "leader_follower_separation",
    "industry_diffusion_trading_confirmation",
    "industry_diffusion_start_lag_repair",
    "industry_breakout_trading_confirmation",
    "leader_strength_relative_turn",
    "pure_industry_start",
    "pure_relative_turn",
    "pure_volume_confirmation",
    "pure_industry_start_relative_turn",
    "pure_high_confidence_replacement",
}
VECTOR_FILES = ("release_manifest.json", "vocabulary.json", "stock_vectors.tsv")
PARAMETERS = {
    "seed_limit": 50,
    "neighbors": 50,
    "candidate_limit": 100,
    "min_support": 2,
    "min_industry_size": 20,
    "min_strong_members": 5,
    "min_breadth": 0.30,
    "strong_return": 0.02,
    "industry_seed_limit": 5,
    "divergence_return_1d": [-0.02, 0.01],
    "divergence_return_3d_max": 0.03,
    "divergence_amount_ratio": 1.0,
    "divergence_clv": 0.5,
    "structure_amount_ratio": 1.5,
    "structure_turnover_ratio": 1.3,
    "structure_clv": 0.7,
    "structure_clv_change": 0.15,
    # Frozen thresholds for the diffusion-starting trigger family.
    "acceleration_min_breadth_5": 0.55,
    "acceleration_min_delta": 0.15,
    "acceleration_max_breadth_20": 0.65,
    "acceleration_min_median_3d": 0.0,
    "lag_min_return_1d": -0.02,
    "lag_max_return_1d": 0.01,
    "lag_max_return_3d": 0.03,
    "lag_min_relative_improvement": 0.01,
    "lag_min_amount_ratio": 1.0,
    "confirmation_min_amount_ratio": 1.5,
    "confirmation_min_clv": 0.60,
    "confirmation_min_clv_change": 0.10,
    "start_prior_breadth_max": 0.35,
    "start_recent_breadth_min": 0.55,
    "start_breadth_delta_min": 0.20,
    "start_sector_amount_ratio": 1.20,
    "breakout_sector_amount_ratio": 1.30,
    "breakout_candidate_amount_ratio": 1.50,
    "breakout_candidate_clv": 0.60,
    "breakout_candidate_clv_change": 0.10,
    "relative_turn_min_improvement": 0.01,
    "pure_prior_breadth_max": 0.50,
    "pure_recent_breadth_min": 0.50,
    "pure_breadth_delta_min": 0.10,
    "pure_relative_improvement": 0.005,
    "pure_amount_ratio": 1.20,
    "pure_clv": 0.55,
    "pure_clv_change": 0.05,
    "high_conf_candidate_limit": 30,
    "high_conf_amount_ratio": 1.50,
    "high_conf_clv": 0.60,
    "high_conf_clv_change": 0.10,
}


def quarter_start(day: date) -> date:
    return date(day.year, ((day.month - 1) // 3) * 3 + 1, 1)


def _clv(bar):
    if not all(math.isfinite(value) for value in (bar.high, bar.low, bar.close)):
        return None
    if bar.high <= bar.low or not bar.low <= bar.close <= bar.high:
        return None
    return (bar.close - bar.low) / (bar.high - bar.low)


def _positive(value):
    return value is not None and math.isfinite(value) and value > 0


class R24MarketDiffusion(Factor):
    days = 21

    def __init__(self, name, trigger, vector_root=None, scoring="consensus"):
        super().__init__(name)
        if trigger not in ROUTES or scoring not in {"consensus", "single_seed", "direct"}:
            raise ValueError("Unknown R-24 market diffusion trigger or scoring mode")
        if scoring != "direct" and not vector_root:
            raise ValueError("R-24 market diffusion requires a quarterly vector_root")
        self.trigger = trigger
        self.scoring = scoring
        self.vector_root = Path(vector_root).resolve() if vector_root else None
        self.last_diagnostics = {}
        self._loaded = None

    def snapshot_files(self, days):
        if self.scoring == "direct":
            return []
        starts = sorted({quarter_start(day) for day in days})
        files = [
            self._snapshot_dir(start) / filename for start in starts for filename in VECTOR_FILES
        ]
        missing = [str(path) for path in files if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing quarterly Word2Vec inputs ({len(missing)}): {missing[0]}"
            )
        return files

    def _snapshot_dir(self, start):
        return self.vector_root / f"{start.year}Q{(start.month - 1) // 3 + 1}"

    def _snapshot(self, day, source):
        start = quarter_start(day)
        if self._loaded and self._loaded[0] == start:
            return self._loaded[1:]
        self.snapshot_files([day])
        root = self._snapshot_dir(start)
        release_path = root / "release_manifest.json"
        release = json.loads(release_path.read_text(encoding="utf-8-sig"))
        train_start = date.fromisoformat(release["training_start"])
        train_end = date.fromisoformat(release["training_end"])
        prior_sessions = source.get_trading_days(
            start - timedelta(days=31), start - timedelta(days=1)
        )
        if (
            not prior_sessions
            or train_end != max(prior_sessions)
            or train_end >= start
            or train_start != start.replace(year=start.year - 5)
            or not release.get("dataset_fingerprint")
        ):
            raise ValueError(f"Invalid quarterly Word2Vec training window or fingerprint: {root}")
        model = R24Word2Vec(str(root / "stock_vectors.tsv"))
        if (
            release.get("dimensions") != model.dimensions
            or release.get("vector_sha256") != model.vector_sha256
            or release.get("vocabulary_sha256") != model.vocabulary_sha256
            or len(model.code_vectors) != len(model.vectors)
        ):
            raise ValueError(f"Quarterly Word2Vec artifact fingerprint or schema mismatch: {root}")
        identity = {
            "quarter_start": start.isoformat(),
            "training_start": train_start.isoformat(),
            "training_end": train_end.isoformat(),
            "dataset_fingerprint": release["dataset_fingerprint"],
            "model_version": model.model_version,
            "vector_sha256": model.vector_sha256,
            "vocabulary_sha256": model.vocabulary_sha256,
            "manifest_sha256": _sha256(release_path),
        }
        self._loaded = (start, model, identity)
        return model, identity

    def _features(self, universe, day, source, rejected):
        sessions = sorted(set(source.get_trading_days(day - timedelta(days=65), day)))[-21:]
        if len(sessions) < 21 or sessions[-1] != day:
            rejected["incomplete_calendar"] += len(universe)
            return {}
        bars = source.get_bars(universe, sessions[0], day)
        turnover = self.trigger == "trading_structure"
        shares = (
            [source.get_fundamentals(universe, d, ["float_shares"]) for d in sessions]
            if turnover
            else []
        )
        features = {}
        for symbol in universe:
            listed = source.get_listing_date(symbol)
            delisted = source.get_delisting_date(symbol)
            if listed is None or listed > sessions[0] or (delisted and delisted <= day):
                rejected["listing_status"] += 1
                continue
            if source.get_is_st(symbol, day) or any(
                source.get_is_suspended(symbol, d) for d in sessions[-2:]
            ):
                rejected["st_suspended_or_resumed"] += 1
                continue
            history = {bar.date: bar for bar in bars.get(symbol, ())}
            if any(d not in history or history[d].volume <= 0 for d in sessions[-2:]):
                rejected["missing_recent_bar"] += 1
                continue
            current, previous = history[day], history[sessions[-2]]
            close, prior_close = _adjusted_close(current), _adjusted_close(previous)
            if close is None or prior_close is None or not _positive(current.amount):
                rejected["invalid_price_or_amount"] += 1
                continue
            r1 = close / prior_close - 1
            sector = source.get_sector(symbol, day)
            if not turnover and not sector:
                rejected["missing_sector"] += 1
                continue
            row = {"r1": r1, "amount": current.amount, "sector": sector}
            if not turnover:
                features[symbol] = row
            if self.trigger != "industry_diffusion":
                if any(d not in history or history[d].volume <= 0 for d in sessions):
                    rejected["incomplete_trading_history"] += 1
                    continue
                window = [history[d] for d in sessions]
                amounts = [bar.amount for bar in window[:-1]]
                clv = _clv(current)
                start_price = _adjusted_close(window[-4])
                if (
                    clv is None
                    or start_price is None
                    or not all(_positive(amount) for amount in amounts)
                ):
                    rejected["invalid_amount_window_or_clv"] += 1
                    continue
                row.update(
                    r3=close / start_price - 1,
                    amount_ratio=current.amount / float(np.median(amounts)),
                    clv=clv,
                    clv_change=clv - _clv(window[-2]) if _clv(window[-2]) is not None else None,
                )
                # Daily breadth and relative-strength changes use only the
                # twenty sessions ending at T.  These fields are shared by
                # the three frozen diffusion-starting routes.
                daily_returns = []
                for left, right in zip(window[:-1], window[1:]):
                    left_close = _adjusted_close(left)
                    right_close = _adjusted_close(right)
                    if left_close is None or right_close is None or left_close <= 0:
                        daily_returns = []
                        break
                    daily_returns.append(right_close / left_close - 1)
                if len(daily_returns) != 20:
                    rejected["invalid_return_window"] += 1
                    continue
                if row["clv_change"] is None:
                    rejected["invalid_previous_clv"] += 1
                    continue
                row["breadth_5_member"] = float(np.mean(np.asarray(daily_returns[-5:]) > 0))
                row["breadth_20_member"] = float(np.mean(np.asarray(daily_returns) > 0))
                row["daily_returns"] = daily_returns
                row["r2"] = daily_returns[-1] + daily_returns[-2]
                row["prior_r1"] = daily_returns[-2]
            if turnover:
                float_shares = [facts.get(symbol, {}).get("float_shares") for facts in shares]
                prev_clv = _clv(window[-2])
                if prev_clv is None or not all(_positive(value) for value in float_shares):
                    rejected["missing_float_shares_or_previous_clv"] += 1
                    continue
                rates = [bar.volume / count for bar, count in zip(window, float_shares)]
                row.update(
                    turnover_ratio=rates[-1] / float(np.median(rates[:-1])),
                    clv_change=clv - prev_clv,
                )
            features[symbol] = row
        if features and self.trigger in {
            "industry_diffusion_acceleration",
            "leader_follower_separation",
            "industry_diffusion_trading_confirmation",
            "industry_diffusion_start_lag_repair",
            "industry_breakout_trading_confirmation",
            "leader_strength_relative_turn",
            "pure_industry_start",
            "pure_relative_turn",
            "pure_volume_confirmation",
            "pure_industry_start_relative_turn",
            "pure_high_confidence_replacement",
        }:
            # Sector-level breadth is calculated from the same PIT feature
            # rows and never uses a future session.
            by_sector = defaultdict(list)
            for symbol, row in features.items():
                by_sector[row["sector"]].append(symbol)
            for sector, names in by_sector.items():
                if len(names) < PARAMETERS["min_industry_size"]:
                    continue
                breadth5 = float(np.mean([features[s]["breadth_5_member"] for s in names]))
                breadth20 = float(np.mean([features[s]["breadth_20_member"] for s in names]))
                median3 = float(np.median([features[s]["r3"] for s in names]))
                median_r1 = float(np.median([features[s]["r1"] for s in names]))
                prior_median = float(np.median([features[s]["prior_r1"] for s in names]))
                recent_breadth = float(np.mean([features[s]["breadth_5_member"] for s in names]))
                prior_breadth = float(np.mean([features[s]["breadth_20_member"] for s in names]))
                sector_amount_ratio = float(np.median([features[s]["amount_ratio"] for s in names]))
                sector_daily = np.asarray(
                    [features[s].get("daily_returns", []) for s in names], dtype=float
                )
                breakout = False
                if sector_daily.ndim == 2 and sector_daily.shape[1] == 20:
                    index_path = np.cumprod(1 + np.nanmedian(sector_daily, axis=0))
                    breakout = bool(index_path[-1] >= np.max(index_path[:-1]))
                for symbol in names:
                    row = features[symbol]
                    row.update(
                        sector_breadth_5=breadth5,
                        sector_breadth_20=breadth20,
                        sector_breadth_delta=breadth5 - breadth20,
                        sector_median_3d=median3,
                        sector_median_r1=median_r1,
                        sector_prior_median_r1=prior_median,
                        relative_strength=row["r1"] - median_r1,
                        prior_relative_strength=row["prior_r1"] - prior_median,
                        sector_recent_breadth=recent_breadth,
                        sector_prior_breadth=prior_breadth,
                        sector_breadth_acceleration=recent_breadth - prior_breadth,
                        sector_amount_ratio=sector_amount_ratio,
                        sector_breakout=breakout,
                    )
        return features

    def _seed_and_pool(self, features):
        p = PARAMETERS
        if self.trigger == "trading_structure":
            fields = ("amount_ratio", "turnover_ratio", "clv_change")
            ranked = {
                field: {
                    symbol: (len(features) - index) / len(features)
                    for index, symbol in enumerate(
                        sorted(features, key=lambda s: (-features[s][field], s))
                    )
                }
                for field in fields
            }
            quality = {s: sum(ranked[field][s] for field in fields) / len(fields) for s in features}
            seeds = [
                s
                for s in sorted(features, key=lambda s: (-quality[s], s))
                if features[s]["amount_ratio"] >= p["structure_amount_ratio"]
                and features[s]["turnover_ratio"] >= p["structure_turnover_ratio"]
                and features[s]["clv"] >= p["structure_clv"]
                and features[s]["clv_change"] >= p["structure_clv_change"]
            ]
            return seeds[: p["seed_limit"]], quality

        members = defaultdict(list)
        for symbol, row in features.items():
            members[row["sector"]].append(symbol)
        if self.trigger in {
            "industry_diffusion_acceleration",
            "leader_follower_separation",
            "industry_diffusion_trading_confirmation",
            "industry_diffusion_start_lag_repair",
            "industry_breakout_trading_confirmation",
            "leader_strength_relative_turn",
        }:
            active = {}
            required = {"breadth_5_member", "breadth_20_member", "r3", "prior_r1", "clv_change"}
            for sector, raw_names in members.items():
                names = [s for s in raw_names if required <= features[s].keys()]
                if len(names) < p["min_industry_size"]:
                    continue
                sample = features[names[0]]
                acceleration = (
                    sample.get("sector_breadth_5", 0) >= p["acceleration_min_breadth_5"]
                    and sample.get("sector_breadth_delta", 0) >= p["acceleration_min_delta"]
                    and sample.get("sector_breadth_20", 1) <= p["acceleration_max_breadth_20"]
                    and sample.get("sector_median_3d", -1) > p["acceleration_min_median_3d"]
                )
                if self.trigger == "industry_diffusion_start_lag_repair":
                    acceleration = (
                        sample.get("sector_prior_breadth", 1) <= p["start_prior_breadth_max"]
                        and sample.get("sector_recent_breadth", 0) >= p["start_recent_breadth_min"]
                        and sample.get("sector_breadth_acceleration", 0)
                        >= p["start_breadth_delta_min"]
                        and sample.get("sector_breakout", False)
                        and sample.get("sector_amount_ratio", 0) >= p["start_sector_amount_ratio"]
                    )
                elif self.trigger == "industry_breakout_trading_confirmation":
                    acceleration = bool(sample.get("sector_breakout", False))
                elif self.trigger == "leader_strength_relative_turn":
                    acceleration = sample.get("sector_median_3d", -1) > 0
                elif self.trigger in {
                    "pure_industry_start",
                    "pure_industry_start_relative_turn",
                    "pure_high_confidence_replacement",
                }:
                    acceleration = (
                        sample.get("sector_prior_breadth", 1) <= p["pure_prior_breadth_max"]
                        and sample.get("sector_recent_breadth", 0) >= p["pure_recent_breadth_min"]
                        and sample.get("sector_breadth_acceleration", 0)
                        >= p["pure_breadth_delta_min"]
                        and sample.get("sector_median_3d", -1) > 0
                    )
                elif self.trigger in {"pure_relative_turn", "pure_volume_confirmation"}:
                    acceleration = sample.get("sector_median_3d", -1) > 0
                if not acceleration:
                    continue
                leaders = [
                    s
                    for s in names
                    if features[s]["r1"] >= p["strong_return"]
                    and features[s]["r3"] > p["acceleration_min_median_3d"]
                ]
                if len(leaders) < p["min_strong_members"]:
                    continue
                ordered = sorted(
                    leaders, key=lambda s: (-features[s]["r1"], -features[s]["amount"], s)
                )
                active[sector] = ordered[: p["industry_seed_limit"]]
            seeds = [s for sector in sorted(active) for s in active[sector]]
            if self.trigger == "industry_diffusion_acceleration":
                pool = {
                    s: features[s]["sector_breadth_delta"]
                    + features[s]["sector_median_3d"]
                    - features[s]["r3"]
                    for s in features
                    if features[s]["sector"] in active
                    and s not in seeds
                    and {"sector_breadth_delta", "sector_median_3d", "r3"} <= features[s].keys()
                }
            else:
                pool = {}
                for s, row in features.items():
                    if row["sector"] not in active or s in seeds:
                        continue
                    if not required <= row.keys():
                        continue
                    lagging = row["relative_strength"] <= 0
                    if self.trigger not in {"pure_industry_start", "pure_volume_confirmation"}:
                        lagging = (
                            p["lag_min_return_1d"] <= row["r1"] <= p["lag_max_return_1d"]
                            and row["r3"] <= p["lag_max_return_3d"]
                            and row["relative_strength"] - row["prior_relative_strength"]
                            >= p["lag_min_relative_improvement"]
                            and lagging
                        )
                    if not lagging:
                        continue
                    if self.trigger in {
                        "leader_follower_separation",
                        "leader_strength_relative_turn",
                        "pure_relative_turn",
                    }:
                        if row["amount_ratio"] >= p["lag_min_amount_ratio"]:
                            if (
                                self.trigger != "pure_relative_turn"
                                or row["relative_strength"] <= 0
                                and row["relative_strength"] - row["prior_relative_strength"]
                                >= p["pure_relative_improvement"]
                            ):
                                pool[s] = row["relative_strength"] - row["prior_relative_strength"]
                    elif self.trigger == "pure_industry_start":
                        if row["relative_strength"] <= 0:
                            pool[s] = row["sector_breadth_acceleration"] - row["r3"]
                    elif self.trigger == "pure_industry_start_relative_turn":
                        if (
                            row["relative_strength"] <= 0
                            and row["relative_strength"] - row["prior_relative_strength"]
                            >= p["pure_relative_improvement"]
                        ):
                            pool[s] = (
                                row["relative_strength"]
                                - row["prior_relative_strength"]
                                + row["sector_breadth_acceleration"]
                            )
                    elif self.trigger == "pure_high_confidence_replacement":
                        if (
                            row["relative_strength"] <= 0
                            and row["relative_strength"] - row["prior_relative_strength"]
                            >= p["pure_relative_improvement"]
                            and row["r3"] <= p["lag_max_return_3d"]
                            and row["amount_ratio"] >= p["high_conf_amount_ratio"]
                            and row["clv"] >= p["high_conf_clv"]
                            and row["clv_change"] is not None
                            and row["clv_change"] >= p["high_conf_clv_change"]
                        ):
                            pool[s] = (
                                row["sector_breadth_acceleration"]
                                + row["relative_strength"]
                                - row["prior_relative_strength"]
                                + row["amount_ratio"] / 10
                                + row["clv_change"]
                            )
                    elif self.trigger == "pure_volume_confirmation":
                        if (
                            row["relative_strength"] <= 0
                            and row["amount_ratio"] >= p["pure_amount_ratio"]
                            and row["clv"] >= p["pure_clv"]
                            and row["clv_change"] is not None
                            and row["clv_change"] >= p["pure_clv_change"]
                        ):
                            pool[s] = row["amount_ratio"] + row["clv_change"]
                    elif self.trigger == "industry_diffusion_start_lag_repair":
                        if row["amount_ratio"] >= p["lag_min_amount_ratio"]:
                            pool[s] = row["relative_strength"] - row["prior_relative_strength"]
                    elif (
                        self.trigger == "industry_breakout_trading_confirmation"
                        and row["amount_ratio"] >= p["breakout_candidate_amount_ratio"]
                        and row["clv"] >= p["breakout_candidate_clv"]
                        and row["clv_change"] is not None
                        and row["clv_change"] >= p["breakout_candidate_clv_change"]
                    ):
                        pool[s] = (
                            row["relative_strength"]
                            - row["prior_relative_strength"]
                            + row["amount_ratio"] / 10
                        )
                    elif (
                        row["amount_ratio"] >= p["confirmation_min_amount_ratio"]
                        and row["clv"] >= p["confirmation_min_clv"]
                        and row["clv_change"] is not None
                        and row["clv_change"] >= p["confirmation_min_clv_change"]
                    ):
                        pool[s] = (
                            row["relative_strength"]
                            - row["prior_relative_strength"]
                            + row["amount_ratio"] / 10
                        )
            return seeds[: p["seed_limit"]], pool
        active = {}
        for sector, names in members.items():
            if len(names) < p["min_industry_size"]:
                continue
            strong = [
                s
                for s in names
                if features[s]["r1"] >= p["strong_return"]
                or math.isclose(features[s]["r1"], p["strong_return"], abs_tol=1e-12)
            ]
            breadth = len(strong) / len(names)
            median_return = float(np.median([features[s]["r1"] for s in names]))
            if (
                len(strong) >= p["min_strong_members"]
                and breadth >= p["min_breadth"]
                and median_return > 0
            ):
                active[sector] = (
                    breadth,
                    len(strong),
                    median_return,
                    deque(
                        sorted(
                            strong, key=lambda s: (-features[s]["r1"], -features[s]["amount"], s)
                        )[: p["industry_seed_limit"]]
                    ),
                )
        groups = [
            active[s][3] for s in sorted(active, key=lambda s: (-active[s][0], -active[s][1], s))
        ]
        seeds = []
        for _ in range(p["industry_seed_limit"]):
            seeds.extend(group.popleft() for group in groups if group)
        if self.trigger == "industry_diffusion":
            pool = {
                s: active[row["sector"]][2] - row["r1"] if row["sector"] in active else 0.0
                for s, row in features.items()
            }
        else:
            low, high = p["divergence_return_1d"]
            pool = {
                s: active[row["sector"]][2] - row["r1"]
                for s, row in features.items()
                if row["sector"] in active
                and "r3" in row
                and low <= row["r1"] <= high
                and row["r3"] <= p["divergence_return_3d_max"]
                and row["amount_ratio"] >= p["divergence_amount_ratio"]
                and row["clv"] >= p["divergence_clv"]
            }
        return seeds[: p["seed_limit"]], pool

    def compute(self, universe, date, data_source):
        model, identity = (
            (None, None) if self.scoring == "direct" else self._snapshot(date, data_source)
        )
        if len({s.split(".", 1)[0] for s in universe}) != len(universe):
            raise ValueError("Duplicate security aliases in R-24 signal universe")
        rejected = Counter()
        features = self._features(sorted(universe), date, data_source, rejected)
        return self._score_features(features, date, model, identity, len(universe), rejected)

    def _score_features(self, features, date, model, identity, universe_size, rejected):
        seeds, pool = self._seed_and_pool(features)
        seed_set = set(seeds)
        usable = [s for s in seeds if model is None or model._vector_for_symbol(s) is not None]
        support = defaultdict(list)
        scores = {}
        if model is None:
            if seeds:
                scores = {
                    s: score
                    for s, score in pool.items()
                    if s not in seed_set and (self.trigger != "industry_diffusion" or score > 0)
                }
        else:
            same_industry = self.trigger == "strength_divergence"
            symbols = [
                s
                for s in sorted(pool)
                if s not in seed_set and model._vector_for_symbol(s) is not None
            ]
            if usable and symbols:
                matrix = np.stack([model._vector_for_symbol(s) for s in symbols])
                sims = np.stack([model._vector_for_symbol(s) for s in usable]) @ matrix.T
                for seed, values in zip(usable, sims):
                    eligible = np.flatnonzero(
                        [
                            value > 0
                            and (
                                not same_industry
                                or features[s]["sector"] == features[seed]["sector"]
                            )
                            for s, value in zip(symbols, values)
                        ]
                    )
                    order = eligible[np.argsort(-values[eligible], kind="stable")][
                        : PARAMETERS["neighbors"]
                    ]
                    for index in order:
                        support[symbols[index]].append((float(values[index]), seed))
            minimum = PARAMETERS["min_support"] if self.scoring == "consensus" else 1
            for symbol, matches in support.items():
                matches.sort(key=lambda item: (-item[0], item[1]))
                if len(matches) >= minimum:
                    scores[symbol] = matches[minimum - 1][0]
        limit = (
            PARAMETERS["high_conf_candidate_limit"]
            if self.trigger == "pure_high_confidence_replacement"
            else PARAMETERS["candidate_limit"]
        )
        ranked = sorted(scores, key=lambda s: (-scores[s], s))[:limit]
        self.last_diagnostics = {
            "signal_date": date.isoformat(),
            "snapshot": identity,
            "raw_seeds": seeds,
            "usable_seeds": usable,
            "seed_industries": {s: features[s]["sector"] for s in seeds},
            "input_symbols": universe_size,
            "eligible_features": len(features),
            "rejected": dict(rejected),
            "candidate_count": len(ranked),
            "supports": {
                s: [
                    {
                        "seed": seed,
                        "similarity": value,
                        "same_industry": bool(features[s]["sector"])
                        and features[s]["sector"] == features[seed]["sector"],
                    }
                    for value, seed in support.get(s, ())
                ]
                for s in ranked
            },
        }
        return {s: scores[s] for s in ranked}

    def preprocess(self, values):
        return values

    def requires(self):
        return ["float_shares"] if self.trigger == "trading_structure" else ["sector"]


def create_factor(params, name):
    return R24MarketDiffusion(name=name, **params)
