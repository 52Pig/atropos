"""Read-only historical fusion. No access to evaluation data or ranking models."""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import os
import re
import uuid
from collections import defaultdict, deque
from datetime import date, datetime, timezone
from pathlib import Path

from recall.combine import normalize_recall_release, round_robin_candidates

ROOT = Path(__file__).resolve().parents[2] / "output" / "recall_fusion_pipeline"
HEADER = "date,symbol,factor,factor_status,factor_version,score,rank,side".split(",")
POLICIES = ["F00", "F01", "F02", "F03"]


ROUND2 = {
    "F07": "rrf60_jaccard60",
    "F12": "max_relative_rank",
    "F13": "sum_inverse_rank",
    "F14": "rrf60_times_one_plus_frequency5",
}


ROUND3 = {
    "F15": "rrf60_decay5_weights_5_4_3_2_1",
    "F16": "rrf60_streak5",
    "F17": "rrf60_best_rank_gain5_min2_scale100",
    "F18": "rrf60_support_gain5_min2_scale_routes_minus1",
}
ROUND4 = {
    "F19": "rrf60_mean_frequency_5_10_20",
    "F20": "f14_reserve_50_new5_by_rrf",
    "F21": "f00_protect400_reorder401_600_by_f14",
    "F22": "rrf60_mean_frequency5_rank_gain_support_gain_new5",
}
ROUND5 = {
    "F23": "rrf60_per_route_frequency_5_10_20",
    "F24": "score_p10_p90_clipped_rrf60_100_frequency_5_10_20",
    "F25": "f19_support_pair_novelty_jaccard20",
    "F26": "f19_recent5_minus_prior15_half",
}
ROUND6 = {
    "F27": "f24_minmax_no_clipping",
    "F28": "f24_route_mean_persistence_5_10_20",
    "F29": "f24_route_mean_inverse_support",
    "F30": "f24_equal_scores_persistence_only",
}
ROUND7 = {
    "F31": "sqrt_support_frequency_5_10_20",
    "F32": "frequency_only_5_10_20",
    "F33": "support_frequency60",
    "F34": "support_frequency20",
    "F35": "f30_single_tie_recent5",
    "F36": "support_decay20_halflife5",
}
RULES = ROUND2 | ROUND3 | ROUND4 | ROUND5 | ROUND6 | ROUND7
WARMUP = {
    "F07": 60,
    "F14": 5,
    **dict.fromkeys(ROUND3, 5),
    **dict.fromkeys(ROUND4, 5),
    "F19": 20,
    **dict.fromkeys(ROUND5, 20),
    **dict.fromkeys(ROUND6, 20),
    **dict.fromkeys(ROUND7, 20),
    "F33": 60,
}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(data):
    return json.dumps(
        data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def write(path, value):
    raw = encode(value)
    path.write_bytes(raw)
    return digest(raw)


def _unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def read(path, expected=None):
    raw = path.read_bytes()
    require(expected is None or expected == digest(raw), f"Checksum mismatch {path}")
    return json.loads(raw, object_pairs_hook=_unique)


def settings(path):
    cfg = read(path)
    require(
        (path.parent / cfg["output_root"]).resolve() == ROOT and ROOT.resolve() == ROOT,
        "Unsafe output",
    )
    require(
        cfg["mode"] == "historical_replay"
        and cfg["identity_mode"] == "legacy_alias"
        and cfg["scope"] == "published"
        and cfg["source"] == "baseline_catalog",
        "Historical catalog only",
    )
    require(
        cfg["schema_version"] == 1
        and cfg["rrf_k"] == 60
        and cfg["budget_grid"] == [300, 400, 500, 600, None]
        and type(cfg["budget"]) is int
        and cfg["budget"] == 500
        and (
            (
                cfg["policies"] == POLICIES
                and cfg["comparison_family"] == ["F02", "F03", "F04", "F05"]
                and cfg["policy_version"] == "1.0.0"
            )
            or (
                cfg["policies"] == ["F00", "F01", "F02", *ROUND2]
                and cfg["comparison_family"] == list(ROUND2)
                and cfg["rules"] == ROUND2
                and cfg["policy_version"] == "2.0.0"
            )
            or (
                cfg["policies"] == ["F00", "F01", "F02", "F14", *ROUND3]
                and cfg["comparison_family"] == list(ROUND3)
                and cfg["rules"] == {"F14": ROUND2["F14"], **ROUND3}
                and cfg["policy_version"] == "3.0.0"
            )
            or (
                cfg["policies"] == ["F00", "F01", "F02", "F14", *ROUND4]
                and cfg["comparison_family"] == list(ROUND4)
                and cfg["rules"] == {"F14": ROUND2["F14"], **ROUND4}
                and cfg["policy_version"] == "4.0.0"
            )
            or (
                cfg["policies"] == ["F00", "F01", "F02", "F14", "F19", *ROUND5]
                and cfg["comparison_family"] == list(ROUND5)
                and cfg["rules"] == {"F14": ROUND2["F14"], "F19": ROUND4["F19"], **ROUND5}
                and cfg["policy_version"] == "5.0.0"
            )
            or (
                cfg["policies"] == ["F00", "F01", "F02", "F24", *ROUND6]
                and cfg["comparison_family"] == list(ROUND6)
                and cfg["rules"] == {"F24": ROUND5["F24"], **ROUND6}
                and cfg["policy_version"] == "6.0.0"
            )
            or (
                cfg["policies"] == ["F00", "F01", "F02", "F30", *ROUND7]
                and cfg["comparison_family"] == list(ROUND7)
                and cfg["rules"] == {"F30": ROUND6["F30"], **ROUND7}
                and cfg["capacity_policy"] == "F10_overlap60_400_600_500_equal_total_date_order"
                and cfg["policy_version"] == "7.0.0"
            )
        ),
        "Unsupported plan",
    )
    return cfg


def snapshot(path, validate, *, early=None):
    cfg = settings(path)
    if early is not None:
        cfg.update(start=early["start"], end=early["end"], policies=["F34"])
    conf = path.parent / cfg["recall_config"]
    recall = read(conf)["recall_pipeline"]
    require(cfg["budget"] == recall["max_merged_candidates"], "Budget mismatch")
    routes = map(normalize_recall_release, recall["factors"])
    specs = [f for f in routes if f.get("status") == "published"]
    names = [f["name"] for f in specs]
    require(names and len(set(names)) == len(names), "Invalid routes")
    root = (conf.parent / recall["baseline_catalog_root"]).resolve()
    if early is not None:
        old = read(root / "catalog.eight_routes.json", early["catalog_sha256"])
        require(
            names == [*old["routes"], "n08_lightgbm"] and len(names) == 9,
            "Unexpected early route set",
        )
        specs, names = specs[:-1], names[:-1]
        require(
            all(f["version"] == old["routes"][f["name"]]["version"] for f in specs),
            "Unexpected historical route version",
        )
    start, end = [date.fromisoformat(cfg[k]) for k in ("start", "end")]
    calendar = (path.parent / cfg["calendar_manifest"]).read_bytes()
    sessions = {}
    prev = None
    for row in csv.DictReader(io.StringIO(calendar.decode("utf-8-sig"))):
        day = row["trade_date"]
        stamp = datetime.fromisoformat(row["as_of"])
        idx = int(row["session_idx"])
        require(
            stamp.strftime("%Y%m%d%z") == day + "+0800"
            and (prev is None or (day > prev[0] and idx == prev[1] + 1)),
            f"Calendar mismatch {day}",
        )
        prev = day, idx
        if start <= stamp.date() <= end:
            sessions[day] = row["as_of"]
    require(
        sessions
        and min(sessions) == start.strftime("%Y%m%d")
        and max(sessions) == end.strftime("%Y%m%d"),
        "Missing calendar endpoints",
    )
    aliases = read(path.parent / cfg["identity_manifest"])
    require(
        all(re.fullmatch("[0-9]{6}", s) for s in [*aliases, *aliases.values()]), "Invalid alias"
    )
    catalog = read(root / "catalog.json")["routes"]
    inputs = {
        "plan": {
            k: v
            for k, v in cfg.items()
            if k not in ("output_root", "identity_manifest", "calendar_manifest", "recall_config")
        },
        "ordered_routes": names,
        "days": sessions,
        "calendar": digest(calendar),
        "aliases": digest(encode(aliases)),
        "routes": {},
        "code": digest(Path(__file__).read_bytes()),
        "limit": recall["candidate_per_factor"],
    }
    paths = {}
    for f in specs:
        name = f["name"]
        entry = catalog[name]
        folder = (root / entry["path"]).resolve()
        require(root in folder.parents, "Invalid route path")
        m = read(folder / "route_manifest.json")
        require(
            m["route_name"] == name
            and m["route_version"] == entry["version"] == f["version"]
            and m["status"] == entry["status"] == "published",
            f"Version mismatch {name}",
        )
        hashes = m["files"]
        missing = [d for d in sessions if d + ".csv" not in hashes]
        require(not missing, f"{name} missing {len(missing)} days {missing[:3]}")
        inputs["routes"][name] = {
            "version": f["version"],
            "manifest": digest(encode(m)),
            "files": {d: hashes[d + ".csv"] for d in sessions},
        }
        paths[name] = folder / "holdings"
    with ThreadPoolExecutor(max_workers=4) as workers:
        checks = [workers.submit(validate, root, start, end, [f]) for f in specs]
        for name, check in zip(names, checks):
            check.result()
            print("Validated", name, flush=True)
    return inputs, paths, aliases


def parse_route(raw, day, name, version, aliases, limit, *, legacy=False):
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    require(next(rows, None) == HEADER, f"Header {name} {day}")
    records = []
    seen = set()
    for dt, symbol, route, status, ver, score, rank, side in rows:
        sid = aliases.get(symbol, symbol)
        require(
            dt == f"{day[:4]}-{day[4:6]}-{day[6:]}"
            and (route, status, ver, side) == (name, "published", version, "long")
            and re.fullmatch("[0-9]{6}", symbol)
            and (symbol if legacy else sid) not in seen
            and math.isfinite(float(score)),
            f"Invalid {name} {day} {symbol}",
        )
        seen.add(symbol if legacy else sid)
        records.append((int(rank), sid, symbol, float(score)))
    records.sort()
    require(
        len(records) <= limit and all(i == r[0] for i, r in enumerate(records, 1)),
        f"Ranks {name} {day}",
    )
    return records


def source_day(inputs, paths, aliases, day):
    result = {}
    for name in inputs["ordered_routes"]:
        spec = inputs["routes"][name]
        path = paths[name] / (day + ".csv")
        raw = path.read_bytes()
        require(digest(raw) == spec["files"][day], f"Source checksum {path}")
        result[name] = parse_route(
            raw, day, name, spec["version"], aliases, inputs["limit"], legacy=True
        )
    return result


class RouteHistory:
    """Take immutable snapshots before observing the current signal session."""

    def __init__(self, trajectory=False, extended=False, detailed=False, long_window=False):
        self.long_window = deque(maxlen=60) if long_window else None
        extended = extended or long_window
        self.detailed = deque(maxlen=20) if detailed else None
        self.extended = deque(maxlen=20) if extended else None
        self.trajectory = deque(maxlen=5) if trajectory or extended else None
        self.overlaps = deque(maxlen=60)
        self.unions = deque(maxlen=5)

    def advance(self, day, routes):
        require(not self.overlaps or self.overlaps[-1][0] < day, "Unordered history")
        context = {}
        if len(self.overlaps) == 60:
            weights = {
                name: 1 / (1 + math.fsum(x[name] for _, x, _ in self.overlaps) / 60)
                for name in routes
            }
            context["F07"] = (weights, digest(encode([(d, h) for d, _, h in self.overlaps])))
        if len(self.unions) == 5:
            freq = defaultdict(int)
            for _, union, _ in self.unions:
                for sid in union:
                    freq[sid] += 1
            context["F14"] = (dict(freq), digest(encode([(d, h) for d, _, h in self.unions])))
        if self.trajectory is not None:
            if len(self.trajectory) == 5:
                previous = tuple(values for _, values, _ in reversed(self.trajectory))
                fingerprint = digest(encode([(d, h) for d, _, h in self.trajectory]))
                for key in ROUND3:
                    context[key] = (previous, fingerprint)
                if self.extended is not None:
                    context["F20"] = context["F21"] = context["F14"]
                    context["F22"] = (previous, fingerprint)
            best = {}
            support = defaultdict(int)
            for records in routes.values():
                seen = set()
                for rank, sid, _, _ in records:
                    if sid not in seen:
                        best[sid] = min(rank, best.get(sid, rank))
                        support[sid] += 1
                        seen.add(sid)
            values = {sid: (r, support[sid]) for sid, r in best.items()}
            self.trajectory.append((day, values, digest(encode(values))))
        sets = {n: {r[1] for r in rows} for n, rows in routes.items()}
        overlap = {
            n: math.fsum(len(a & b) / max(1, len(a | b)) for m, b in sets.items() if m != n)
            for n, a in sets.items()
        }
        h = digest(encode({n: sorted(v) for n, v in sets.items()}))
        if self.extended is not None:
            if len(self.extended) == 20:
                points = defaultdict(int)
                for age, (_, union, _) in enumerate(reversed(self.extended), 1):
                    weight = 7 if age <= 5 else 3 if age <= 10 else 1
                    for sid in union:
                        points[sid] += weight
                context["F19"] = (
                    dict(points),
                    digest(encode([(d, x) for d, _, x in self.extended])),
                )
                context["F24"] = context["F19"]
                for key in ROUND6:
                    context[key] = context["F19"]
                if self.long_window is not None:
                    fingerprint = context["F19"][1]
                    context["F31"] = context["F32"] = context["F19"]
                    context["F35"] = ((context["F19"][0], context["F14"][0]), fingerprint)
                    count = defaultdict(int)
                    decay = defaultdict(int)
                    weights = [round(1_000_000 * 2 ** (-age / 5)) for age in range(20)]
                    for w, (_, ids, _) in zip(weights, reversed(self.extended)):
                        for sid in ids:
                            count[sid] += 1
                            decay[sid] += w
                    context["F34"] = ((dict(count), 20), fingerprint)
                    context["F36"] = ((dict(decay), sum(weights)), fingerprint)
            self.extended.append((day, set().union(*sets.values()), h))
        if self.detailed is not None:
            if len(self.detailed) == 20:
                points, fingerprint = context["F19"]
                prior = defaultdict(int)
                by_route = {n: defaultdict(int) for n in routes}
                pairs = defaultdict(float)
                for age, (members, similarities) in enumerate(reversed(self.detailed), 1):
                    weight = 7 if age <= 5 else 3 if age <= 10 else 1
                    if age > 5:
                        for sid in set().union(*members.values()):
                            prior[sid] += 1
                    for name, ids in members.items():
                        for sid in ids:
                            by_route[name][sid] += weight
                    for key, value in similarities.items():
                        pairs[key] += value / 20
                context["F23"] = (by_route, fingerprint)
                context["F25"] = ((points, dict(pairs)), fingerprint)
                context["F26"] = ((points, context["F14"][0], dict(prior)), fingerprint)
            self.detailed.append(
                (
                    sets,
                    {
                        (a, b): len(x & y) / max(1, len(x | y))
                        for a, x in sets.items()
                        for b, y in sets.items()
                        if a != b
                    },
                )
            )
        if self.long_window is not None:
            if len(self.long_window) == 60:
                counts = defaultdict(int)
                for _, ids, _ in self.long_window:
                    for sid in ids:
                        counts[sid] += 1
                context["F33"] = (
                    (dict(counts), 60),
                    digest(encode([(d, x) for d, _, x in self.long_window])),
                )
            self.long_window.append((day, set().union(*sets.values()), h))
        self.overlaps.append((day, overlap, h))
        self.unions.append((day, set().union(*sets.values()), h))
        return context


def trajectory_bonus(policy, sid, items, previous, route_count):
    """Five preceding sessions, newest first. Absence is not a poor rank."""
    if policy == "F15":
        return sum(5 - i for i, day in enumerate(previous) if sid in day) / 15
    if policy == "F16":
        return next((i for i, day in enumerate(previous) if sid not in day), 5) / 5
    observed = [day[sid] for day in previous if sid in day]
    n = len(observed)
    if n < 2:
        return 0
    if policy == "F17":
        return max(0, sum(r for r, _ in observed) - n * min(items)[0]) / (100 * n)
    return max(0, n * len(items) - sum(v for _, v in observed)) / (n * max(1, route_count - 1))


def fuse_day(routes, policy, history=None):
    """Return the complete order, all route evidence and optional fusion scores."""
    require(policy in POLICIES or policy in RULES, "Unsupported policy or missing dated weights")
    groups = defaultdict(list)
    lists = {}
    for index, (name, records) in enumerate(routes.items()):
        lists[name] = [r[1] for r in records]
        for rank, sid, symbol, score in records:
            if groups[sid] and groups[sid][-1][1] == index:
                continue
            groups[sid].append((rank, index, name, symbol, score))
    if policy in ("F00", "F01"):
        return round_robin_candidates(lists, lists, len(groups)), groups, {}

    bounds = {}
    weights = {}
    if (policy == "F24" or policy in ROUND6) and history:
        for name, records in routes.items():
            values = sorted(r[3] for r in records)
            if values:
                last = len(values) - 1
                bounds[name] = (
                    (values[0], values[-1])
                    if policy == "F27"
                    else (values[last // 10], values[(9 * last + 9) // 10])
                )
                ids = sorted(set(lists[name]))
                if policy == "F28":
                    weights[name] = 1 + sum(history[0].get(sid, 0) for sid in ids) / (60 * len(ids))
                elif policy == "F29":
                    weights[name] = 1 + math.fsum(1 / len(groups[sid]) for sid in ids) / len(ids)

    def score(sid, items):
        if policy == "F03":
            return float(len(items))
        if policy == "F07" and history:
            return sum(history[0][r[2]] / (60 + r[0]) for r in items)
        if policy == "F12":
            return max(1 - (r[0] - 1) / len(lists[r[2]]) for r in items)
        if policy == "F13":
            return sum(1 / r[0] for r in items)
        base = sum(1 / (60 + r[0]) for r in items)
        if policy in ROUND3 and history:
            return base * (1 + trajectory_bonus(policy, sid, items, history[0], len(routes)))
        if policy in ROUND7 and history:
            support = len(items)
            if policy in ("F31", "F32"):
                factor = math.sqrt(support) if policy == "F31" else 1
                return factor * (60 + history[0].get(sid, 0))
            if policy == "F35":
                points, _ = history[0]
                # Keep F30's floating-point ties intact until the secondary sort.
                return sum(1 / 110.5 for _ in items) * (1 + points.get(sid, 0) / 60)
            counts, total = history[0]
            return support * (total + counts.get(sid, 0))
        if policy == "F23" and history:
            return sum((1 + history[0][r[2]].get(sid, 0) / 60) / (60 + r[0]) for r in items)
        if (policy == "F24" or policy in ROUND6) and history:
            adjusted = 0.0
            for _, _, name, _, value in items:
                low, high = bounds[name]
                q = min(1, max(0, (value - low) / (high - low))) if high > low else 0.5
                if policy == "F30":
                    q = 0.5
                adjusted += weights.get(name, 1) / (61 + 99 * (1 - q))
            return adjusted * (1 + history[0].get(sid, 0) / 60)
        if policy == "F25" and history:
            points, pairs = history[0]
            novelty = [1 - pairs[a[2], b[2]] for i, a in enumerate(items) for b in items[i + 1 :]]
            return base * (1 + points.get(sid, 0) / 60) * (1 + sum(novelty) / max(1, len(novelty)))
        if policy == "F26" and history:
            points, recent, prior = history[0]
            change = recent.get(sid, 0) / 5 - prior.get(sid, 0) / 15
            return base * (1 + points.get(sid, 0) / 60) * (1 + change / 2)
        if policy == "F19" and history:
            return base * (1 + history[0].get(sid, 0) / 60)
        if policy == "F22" and history:
            previous = history[0]
            frequency = sum(sid in row for row in previous) / 5
            improvement = sum(
                trajectory_bonus(key, sid, items, previous, len(routes)) for key in ("F17", "F18")
            )
            return base * (1 + (frequency + improvement + int(not frequency)) / 4)
        if policy in ("F14", "F20", "F21") and history:
            return base * (1 + history[0].get(sid, 0) / 5)
        return base

    scores = {sid: score(sid, items) for sid, items in groups.items()}
    order = sorted(groups, key=lambda sid: (-scores[sid], *min(groups[sid])[:2], sid))
    if history and policy == "F35":
        # Within primary score ties retain the positions of multi-source stocks.
        tied = defaultdict(list)
        for i, sid in enumerate(order):
            if len(groups[sid]) == 1:
                tied[scores[sid]].append(i)
        for indices in tied.values():
            ids = sorted((order[i] for i in indices), key=lambda sid: -history[0][1].get(sid, 0))
            for i, sid in zip(indices, ids):
                order[i] = sid
    if history and policy == "F20":
        # Reserve up to 50 places, then fill the remaining budget in F14 order.
        fresh = {sid for sid in order if sid not in history[0]}
        reserved = set([sid for sid in order if sid in fresh][:50])
        keep = reserved | set([sid for sid in order if sid not in reserved][: 500 - len(reserved)])
        order.sort(key=lambda sid: sid not in keep)
    if history and policy == "F21":
        baseline = round_robin_candidates(lists, lists, len(groups))
        boundary = set(baseline[400:600])
        order = baseline[:400] + [sid for sid in order if sid in boundary] + baseline[600:]
    return order, groups, scores


def _schemas():
    import pyarrow as pa

    s, i, f = pa.string(), pa.int64(), pa.float64()
    base = [("signal_date", s), ("security_id", s), ("symbol", s)]
    return {
        "evidence": pa.schema(
            base
            + [
                ("route_name", s),
                ("route_version", s),
                ("side", s),
                ("route_index", i),
                ("rank", i),
                ("score", f),
            ]
        ),
        "union": pa.schema(
            base
            + [
                ("decision", s),
                ("fusion_rank", i),
                ("support_count", i),
                ("best_rank", i),
                ("fusion_score", f),
                ("selected", pa.bool_()),
            ]
        ),
        "candidates": pa.schema(
            base
            + [
                ("pool_id", s),
                ("as_of", s),
                ("pool_rank", i),
                ("routes", pa.list_(s)),
                ("route_ranks", pa.list_(i)),
            ]
        ),
    }


def tables(inputs, day, routes, policy, pool_id, history=None):
    order, groups, scores = fuse_day(routes, policy, history)
    stamp = inputs["days"][day]
    budget = len(order) if policy == "F01" else inputs["plan"]["budget"]
    evidence = [
        (day, sid, symbol, name, inputs["routes"][name]["version"], "long", idx, rank, score)
        for idx, (name, records) in enumerate(routes.items())
        for rank, sid, symbol, score in records
    ]
    union = []
    candidates = []
    for i, sid in enumerate(order, 1):
        items = groups[sid]
        best = min(items)
        base = (day, sid, best[3])
        keep = i <= budget
        union.append(
            (*base, "kept" if keep else "budget_cut", i, len(items), best[0], scores.get(sid), keep)
        )
        if keep:
            candidates.append(
                (*base, pool_id, stamp, i, [r[2] for r in items], [r[0] for r in items])
            )
    return {"evidence": evidence, "union": union, "candidates": candidates}


def now():
    return datetime.now(timezone.utc).isoformat()


def _save_day(folder, inputs, day, routes, policy, pool_id, schemas, history=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    data = tables(inputs, day, routes, policy, pool_id, history)
    folder.mkdir(parents=True)
    files = {}
    for key, rows in data.items():
        schema = schemas[key]
        cols = list(zip(*rows)) if rows else [[] for _ in schema]
        table = pa.Table.from_arrays(
            [pa.array(c, type=field.type) for field, c in zip(schema, cols)], schema=schema
        )
        path = folder / (key + ".parquet")
        pq.write_table(table, path, compression="zstd")
        files[key] = {"rows": len(rows), "sha256": digest(path.read_bytes())}
    kept = {r[1] for r in data["candidates"]}
    counts = {name: len(r) for name, r in routes.items()}
    sizes = {r[1]: r[5] for r in data["union"]}
    first = {}
    for r in data["evidence"]:
        first[r[1]] = min(first.get(r[1], (r[7], r[6])), (r[7], r[6]))
    stats = {
        name: {
            "unique": sum(sizes[s] == 1 for s in {r[1] for r in records}),
            "kept": len(kept & {r[1] for r in records}),
            "first": sum(first[s][1] == i for s in {r[1] for r in records}),
        }
        for i, (name, records) in enumerate(routes.items())
    }
    key = [
        day,
        inputs["days"][day],
        policy,
        inputs["plan"]["budget"],
        inputs["ordered_routes"],
        data["evidence"],
        [inputs["routes"][n]["files"][day] for n in routes],
    ]
    if policy in RULES:
        key.extend([RULES[policy], history[1] if history else None])
    audit = {
        "date": day,
        "as_of": inputs["days"][day],
        "generated_at": now(),
        "pit_verified": False,
        "day_input_sha256": digest(encode(key)),
        "files": files,
        "raw_rows": sum(counts.values()),
        "unique_count": len(sizes),
        "duplicates": sum(counts.values()) - len(sizes),
        "sent": len(kept),
        "cut": len(sizes) - len(kept),
        "empty_routes": [n for n, v in counts.items() if not v],
        "route_counts": counts,
        "contribution": stats,
        "unmapped": None,
        "alias_collisions": {
            n: len(rows) - len({r[1] for r in rows}) for n, rows in routes.items()
        },
    }
    if policy in WARMUP:
        audit["history_sha256"] = history[1] if history else None
        audit["warmup"] = history is None
        if policy == "F07" and history:
            audit["weights"] = history[0]
    return write(folder / "audit.json", audit)


def build_pool(path, validate):
    print("Validating published holdings", flush=True)
    inputs, paths, aliases = snapshot(path, validate)
    identity = digest(encode(inputs))
    batch = ROOT / "pools" / identity[:16]
    lock = batch.with_suffix(".lock")
    batch.parent.mkdir(parents=True, exist_ok=True)
    require(batch.parent.resolve() == batch.parent, "Redirected output")
    stage = ROOT / "staging" / uuid.uuid4().hex
    require(stage.resolve() == stage, "Redirected staging")
    day = None
    with lock.open("x") as f:
        print(os.getpid(), now(), stage, file=f)
    try:
        require(not batch.exists(), f"Already frozen: {batch}")
        stage.mkdir(parents=True)
        write(stage / "inputs.json", inputs)
        schemas = _schemas()
        policies = {
            k: {
                "pool_id": digest(encode([identity, k])),
                "budget": None if k == "F01" else 500,
                "days": {},
            }
            for k in inputs["plan"]["policies"]
        }

        history = RouteHistory(
            trajectory="F15" in policies,
            extended="F19" in policies or "F24" in policies,
            detailed="F23" in policies,
            long_window="F31" in policies,
        )

        def generate(d, routes, context):
            return {
                k: _save_day(
                    stage / k / "days" / d,
                    inputs,
                    d,
                    routes,
                    k,
                    m["pool_id"],
                    schemas,
                    context.get(k),
                )
                for k, m in policies.items()
            }

        days = list(inputs["days"])
        with ThreadPoolExecutor(max_workers=4) as workers:
            for start in range(0, len(days), 20):
                jobs = {}
                for d in days[start : start + 20]:
                    day = d
                    routes = source_day(inputs, paths, aliases, d)
                    context = (
                        history.advance(d, routes)
                        if "F14" in policies or "F24" in policies or "F31" in policies
                        else {}
                    )
                    jobs[d] = workers.submit(generate, d, routes, context)
                for day, job in jobs.items():
                    for k, value in job.result().items():
                        policies[k]["days"][day] = value
                if start % 100 == 0:
                    print(now(), start + len(jobs), day, flush=True)
        manifests = {}
        for k, meta in policies.items():
            manifests[k] = write(
                stage / k / "manifest.json",
                dict(
                    meta,
                    policy=k,
                    inputs_sha256=identity,
                    status="complete",
                    pit_verified=False,
                    ordered_routes=inputs["ordered_routes"],
                    expected_days=len(inputs["days"]),
                    completed_days=len(meta["days"]),
                    schema_version=1,
                    mode="historical_replay",
                    policy_version=inputs["plan"]["policy_version"],
                ),
            )
        write(
            stage / "manifest.json",
            {
                "status": "complete",
                "inputs_sha256": identity,
                "policies": manifests,
                "pit_verified": False,
            },
        )
        stage.rename(batch)
        return batch / "manifest.json"
    except Exception as exc:
        if stage.exists():
            write(
                stage / "errors.json", {"date": day, "code": type(exc).__name__, "actual": str(exc)}
            )
        raise
    finally:
        lock.unlink()


def open_batch(path, manifest):
    cfg = settings(path)
    batch = manifest.resolve().parent
    require(batch.parent == ROOT / "pools" and manifest.name == "manifest.json", "Unexpected batch")
    meta = read(manifest)
    identity = meta["inputs_sha256"]
    inputs = read(batch / "inputs.json", identity)
    require(
        meta["status"] == "complete"
        and batch.name == identity[:16]
        and inputs["plan"]
        == {
            k: v
            for k, v in cfg.items()
            if k not in ("output_root", "identity_manifest", "calendar_manifest", "recall_config")
        },
        "Plan mismatch",
    )
    policies = {}
    for k in cfg["policies"]:
        m = read(batch / k / "manifest.json", meta["policies"][k])
        require(
            m["policy"] == k
            and m["inputs_sha256"] == identity
            and m["pool_id"] == digest(encode([identity, k]))
            and m["status"] == "complete"
            and list(m["days"]) == list(inputs["days"]),
            "Invalid pool",
        )
        policies[k] = m
    return batch, inputs, policies


def load_day(batch, meta, day):
    import pyarrow.parquet as pq

    folder = batch / meta["policy"] / "days" / day
    audit = read(folder / "audit.json", meta["days"][day])
    require(audit["date"] == day, "Wrong date")
    rows = {}
    for key, schema in _schemas().items():
        raw = (folder / (key + ".parquet")).read_bytes()
        info = audit["files"][key]
        require(digest(raw) == info["sha256"], f"Corrupt {folder} {key}")
        table = pq.ParquetFile(io.BytesIO(raw)).read(use_threads=False)
        require(table.schema == schema and table.num_rows == info["rows"], "Invalid Parquet")
        rows[key] = list(zip(*(c.to_pylist() for c in table.columns)))
    return rows


def checked_days(path, manifest):
    batch, inputs, policies = open_batch(path, manifest)
    history = RouteHistory(
        trajectory="F15" in policies,
        extended="F19" in policies or "F24" in policies,
        detailed="F23" in policies,
        long_window="F31" in policies,
    )
    for j, day in enumerate(inputs["days"], 1):
        routes = {n: [] for n in inputs["ordered_routes"]}
        orders = {}
        for k, m in policies.items():
            rows = load_day(batch, m, day)
            if k == "F00":
                for _, sid, symbol, n, _, _, _, rank, score in rows["evidence"]:
                    routes[n].append((rank, sid, symbol, score))
                for records in routes.values():
                    require(
                        len(set(r[2] for r in records)) == len(records)
                        and all(
                            r[0] == i and math.isfinite(r[3]) for i, r in enumerate(records, 1)
                        ),
                        "Invalid evidence",
                    )
                context = (
                    history.advance(day, routes)
                    if "F14" in policies or "F24" in policies or "F31" in policies
                    else {}
                )
            if k in WARMUP:
                audit = read(batch / k / "days" / day / "audit.json", m["days"][day])
                require(
                    audit["history_sha256"] == (context[k][1] if k in context else None)
                    and audit["warmup"] == (k not in context),
                    "Wrong history",
                )
            require(
                rows == tables(inputs, day, routes, k, m["pool_id"], context.get(k)),
                f"Replay mismatch {day} {k}",
            )
            orders[k] = [r[1] for r in rows["candidates"]]
        if j % 100 == 0:
            print(now(), j, day, flush=True)
        yield day, routes, orders


def verify_pool(path, manifest):
    return sum(1 for _ in checked_days(path, manifest))


def n08_order(union, scores):
    """Stable F01 order resolves ties and fills missing scores last."""
    require(all(math.isfinite(x) for x in scores.values()), "Invalid N08 probability")
    return sorted(union, key=lambda k: -scores.get(k, -1))


def n08_source(path):
    cfg = read(path)
    inputs = read(ROOT / "pools" / cfg["source"] / "inputs.json", cfg["input_sha256"])
    folder = ROOT / "diagnostics" / "31e80225fd131423"
    lock = read(folder / "manifest.json", cfg["diagnostics"])
    require(
        lock["batch"] == cfg["source"]
        and lock["status"] == "complete"
        and list(lock["files"]) == list(inputs["days"])
        and cfg["budget"] == 500
        and cfg["comparison_family"] == ["F37"]
        and cfg["cutoff"] == "23:59:59+08:00"
        and cfg["rule"] == "N08 descending, ties and missing last by F00 order",
        "Invalid F37 plan",
    )
    return cfg, inputs, folder, lock


def freeze_n08(path):
    """Score frozen union using published out-of-fold engines, without labels."""
    import gzip
    import numpy as np
    import pyarrow.parquet as pq
    from recall import recall_n08_lightgbm as model

    cfg, inputs, folder, lock = n08_source(path)
    aliases = read(path.parent / cfg["identity_manifest"])
    require(digest(encode(aliases)) == inputs["aliases"], "Wrong alias snapshot")
    root = ROOT.parent / "models" / "recall" / model.ROUTE / model.VERSION
    release = model.load_release(root / "release.json", cfg["model_sha256"])
    fingerprint = digest(
        encode(
            [cfg, digest(Path(__file__).read_bytes()), digest(Path(model.__file__).read_bytes())]
        )
    )
    dest = ROOT / "diagnostics" / fingerprint[:16]
    require(not dest.exists(), "Already frozen")
    stage = ROOT / "staging" / uuid.uuid4().hex
    stage.mkdir(parents=True)
    files = {}
    missing = {}
    days = iter(inputs["days"])
    for year, fold in sorted(release["years"].items()):
        engine = model.LightGBMEngine(root / fold["batch"], int(year), release["features"])
        for month in range(1, 13):
            file = (
                ROOT.parent / "inputs" / model.ROUTE / model.VERSION / f"{year}{month:02}.parquet"
            )
            require(model.digest(file) == release["inputs"][file.name], "Wrong feature hash")
            data = pq.read_table(
                file, columns=["signal_date", "symbol", "as_of", *release["features"]]
            )
            dates = data["signal_date"].to_numpy()
            symbols = data["symbol"].to_numpy()
            stamps = data["as_of"].to_numpy()
            x = np.column_stack([data[f].to_numpy() for f in release["features"]])
            cuts = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1, len(dates)]
            for i, j in zip(cuts, cuts[1:]):
                dt = dates[i]
                day = dt.replace("-", "")
                require(
                    day == next(days, None) and np.all(stamps[i:j] == dt + "T" + cfg["cutoff"]),
                    "Wrong feature cutoff",
                )
                raw = (folder / (day + ".json.gz")).read_bytes()
                require(digest(raw) == lock["files"][day], "Source changed")
                item = json.loads(gzip.decompress(raw))
                values = engine.predict(dt, x[i:j])
                ids = [aliases.get(s, s) for s in symbols[i:j]]
                top = [ids[k] for k in model.top100(symbols[i:j], values)]
                require(top == dict(item["routes"])[model.ROUTE], f"Top100 mismatch {day}")
                scores = {}
                for sid, val in zip(ids, values):
                    scores[sid] = max(scores.get(sid, -1), float(val))
                orders = item["orders"]
                union = orders["F01"]
                order = n08_order(union, scores)
                item["orders"] = {k: orders[k] for k in ("F00", "F01", "F02", "F34")}
                item["orders"]["F37"] = order[:500]
                item["scores"] = {k: scores.get(k) for k in union}
                item["cutoff"] = dt + "T" + cfg["cutoff"]
                missing[day] = [
                    len(set(union) - scores.keys()),
                    len(set(order[:500]) - scores.keys()),
                ]
                blob = gzip.compress(encode(item), compresslevel=1, mtime=0)
                (stage / (day + ".json.gz")).write_bytes(blob)
                files[day] = digest(blob)
            print(file.name, len(files), flush=True)
    require(next(days, None) is None, "Incomplete N08 replay")
    write(
        stage / "manifest.json",
        dict(
            id=fingerprint,
            plan=cfg,
            files=files,
            batch=lock["batch"],
            pools={
                **{k: lock["pools"][k] for k in ("F00", "F01", "F02", "F34")},
                "F37": fingerprint,
            },
            status="complete",
            mode="unlabelled",
            alias_collisions=lock["alias_collisions"],
            missing=missing,
        ),
    )
    stage.rename(dest)
    print(dest, flush=True)


HYBRIDS = {
    "F38": "双榜等权名次和",
    "F39": "双榜最差名次优先改善",
    "F40": "双榜交替去重",
    "F41": "保护多路共识后按模型填充",
    "F42": "模型缺分由持续性名次代替",
    "F43": "保护模型前400后按持续性填充",
    "F44": "模型与持续性按覆盖率加权",
    "F45": "模型与持续性分歧由独立支持路数裁决",
}


def hybrid_orders(item):
    from collections import Counter

    orders = item["orders"]
    union = orders["F01"]
    scores = {k: v for k, v in item["scores"].items() if v is not None}
    model = n08_order(union, scores)
    trend = orders["F34"]
    require(
        model[:500] == orders["F37"]
        and len(set(trend)) == 500
        and set(trend) <= set(union)
        and set(item["scores"]) == set(union),
        "Hybrid source mismatch",
    )
    support = Counter(s for name, seq in item["routes"] if name != "n08_lightgbm" for s in set(seq))
    n = len(union)
    a = dict.fromkeys(union, 501)
    a.update({s: i for i, s in enumerate(trend, 1)})
    b = {s: i for i, s in enumerate(model, 1)}
    both = set(trend) & set(model[:500])
    hits = len(scores)

    def take(key):
        return sorted(union, key=key)[:500]

    return {
        "F38": take(lambda s: a[s] + b[s]),
        "F39": take(lambda s: (max(a[s], min(501, b[s])), a[s] + min(501, b[s]))),
        "F40": list(dict.fromkeys(x for pair in zip(model, trend) for x in pair))[:500],
        "F41": take(lambda s: (support[s] < 2, b[s])),
        "F42": take(lambda s: b[s] if s in scores else a[s]),
        "F43": list(dict.fromkeys(model[:400] + trend))[:500],
        "F44": take(lambda s: hits * b[s] + (n - hits) * a[s]),
        "F45": take(lambda s: (s not in both, min(a[s], b[s]) > 500, -support[s], a[s] + b[s])),
    }


def hybrid_source(path):
    cfg = read(path)
    base, inputs, _, _ = n08_source(path.with_name("recall_fusion_n08.json"))
    folder = ROOT / "diagnostics" / "b25ed73587310013"
    lock = read(folder / "manifest.json", cfg["parent_sha256"])
    require(
        lock["plan"] == base
        and cfg["source"] == base["source"]
        and cfg["comparison_family"] == list(HYBRIDS)
        and cfg["rules"] == HYBRIDS
        and list(lock["files"]) == list(inputs["days"]),
        "Invalid hybrid plan",
    )
    return cfg, inputs, folder, lock


FALLBACKS = {
    "F46": "缺分股全部优先",
    "F47": "缺分股按轮询名次",
    "F48": "等量缺分随机对照",
    "F49": "缺分按并集占比留额",
    "F50": "保护共识后按 F42",
    "F51": "有分股模型与持续性四比一",
    "F52": "保留全部 F34 缺分股",
    "F53": "缺分等量按独立支持数",
}


def f51_csv(day, item):
    stamp = datetime.strptime(day, "%Y%m%d").date().isoformat()
    require(item["cutoff"] == stamp + "T23:59:59+08:00", "Wrong F51 date")
    orders = item["orders"]
    union = orders["F01"]
    scores = item["scores"]
    require(len(union) == len(scores) and set(scores) == set(union), "Wrong F51 universe")
    model = n08_order(union, {s: p for s, p in scores.items() if p is not None})
    trend = {s: i for i, s in enumerate(orders["F34"], 1)}
    keys = {
        s: 5 * trend.get(s, 501) if scores[s] is None else 4 * i + trend.get(s, 501)
        for i, s in enumerate(model, 1)
    }
    chosen = sorted(union, key=keys.get)[:500]
    require(chosen == orders["F51"], "F51 ranking mismatch")
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(HEADER)
    for rank, s in enumerate(chosen, 1):
        require(re.fullmatch("[0-9]{6}", s), "Bad F51 ID")
        writer.writerow([stamp, s, "F51", "published", "1.0.0", -keys[s], rank, "long"])
    return stream.getvalue().encode("utf-8-sig")


def early_order(routes, previous):
    """All probabilities missing: F51 reduces to F34, using only prior unions."""
    from collections import Counter

    history = None
    if len(previous) == 20:
        counts = Counter(s for members in previous for s in members)
        history = ((counts, 20), None)
    order, _, _ = fuse_day(routes, "F34", history)
    previous.append(set(order))
    return order[:500]


def export_early(path, cfg):
    from tempfile import TemporaryDirectory
    from backtest.recall_pipeline.baseline_catalog import validate_baseline_catalog

    require(
        cfg["mode"] == "historical_replay"
        and cfg["recall_fusion_published"] is False
        and (cfg["start"], cfg["end"], cfg["budget"]) == ("2000-01-04", "2015-12-31", 500),
        "Invalid early replay",
    )
    inputs, paths, aliases = snapshot(
        path.with_name("recall_fusion_round7.json"), validate_baseline_catalog, early=cfg
    )
    require(len(inputs["days"]) == 3871, "Incomplete early calendar")
    dest = ROOT / "pools" / "F51_8route_fallback_2000_2015"
    previous = deque(maxlen=20)
    files = {}
    with TemporaryDirectory(dir=ROOT / "staging") as tmp:
        stage = Path(tmp)
        (stage / "holdings").mkdir()
        for i, day in enumerate(inputs["days"], 1):
            routes = source_day(inputs, paths, aliases, day)
            order = early_order(routes, previous)
            out = io.StringIO(newline="")
            writer = csv.writer(out)
            writer.writerow(HEADER)
            for rank, sid in enumerate(order, 1):
                writer.writerow(
                    [
                        datetime.strptime(day, "%Y%m%d").date(),
                        sid,
                        cfg["policy"],
                        "exploratory",
                        "1.0.0",
                        -5 * rank,
                        rank,
                        "long",
                    ]
                )
            name = day + ".csv"
            data = out.getvalue().encode()
            (stage / "holdings" / name).write_bytes(data)
            files[name] = digest(data)
            if i % 500 == 0:
                print(i, day, flush=True)
        manifest = {
            **cfg,
            "files": files,
            "routes": inputs["ordered_routes"],
            "inputs": {k: inputs[k] for k in ("calendar", "aliases")},
            "route_manifests": {k: v["manifest"] for k, v in inputs["routes"].items()},
            "missing": "n08_lightgbm: no model",
            "warmup": "first 20 sessions F02",
            "score": "-5 * F34 rank",
        }
        if dest.exists():
            require(
                read(dest / "manifest.json") == manifest
                and {p.name: digest(p.read_bytes()) for p in (dest / "holdings").glob("*.csv")}
                == files,
                "Changed historical fallback",
            )
        else:
            write(stage / "manifest.json", manifest)
            stage.rename(dest)
    return dest


def export_holdings(path):
    import gzip
    from tempfile import TemporaryDirectory

    cfg = read(path)
    if cfg.get("policy") == "F51_8route_fallback":
        return export_early(path, cfg)
    require(
        cfg["policy"] == "F51"
        and cfg["version"] == "1.0.0"
        and cfg.get("recall_fusion_published") is True
        and "status" not in cfg
        and cfg["mode"] == "historical_replay"
        and cfg["budget"] == 500
        and re.fullmatch("[0-9a-f]{16}", cfg["source"]),
        "Invalid published fusion",
    )
    folder = ROOT / "diagnostics" / cfg["source"]
    lock = read(folder / "manifest.json", cfg["manifest_sha256"])
    require(
        lock["mode"] == "unlabelled" and lock["status"] == "complete" and lock["files"],
        "Incomplete source",
    )
    dest = ROOT / "pools" / "F51_v1.0.0"
    files = {}
    existing = dest.exists()
    with TemporaryDirectory(dir=ROOT / "staging") as tmp:
        stage = Path(tmp)
        (stage / "holdings").mkdir()
        for i, (day, checksum) in enumerate(lock["files"].items(), 1):
            require(re.fullmatch("[0-9]{8}", day), "Invalid session")
            raw = (folder / (day + ".json.gz")).read_bytes()
            require(digest(raw) == checksum, f"Changed source {day}")
            data = f51_csv(day, json.loads(gzip.decompress(raw)))
            name = day + ".csv"
            target = (dest if existing else stage) / "holdings" / name
            if not existing:
                target.write_bytes(data)
            require(target.read_bytes() == data, f"F51 CSV mismatch {day}")
            files[name] = digest(data)
            if i % 500 == 0:
                print(i, day, flush=True)
        manifest = {
            **{k: v for k, v in cfg.items() if k != "recall_fusion_published"},
            "status": "published",  # Preserve the frozen output schema.
            "pool_id": lock["pools"]["F51"],
            "files": files,
            "score": "negative F51 sorting key",
        }
        if existing:
            require(
                read(dest / "manifest.json") == manifest
                and {f.name for f in (dest / "holdings").glob("*.csv")} == set(files),
                "Changed export",
            )
        else:
            write(stage / "manifest.json", manifest)
            stage.rename(dest)
    return dest


def fallback_orders(item, day):
    from collections import Counter

    orders = item["orders"]
    union = orders["F01"]
    require(orders["F42"] == hybrid_orders(item)["F42"], "Invalid F42")
    missing = {s for s, v in item["scores"].items() if v is None}
    model = n08_order(union, {s: v for s, v in item["scores"].items() if v is not None})
    scored = [s for s in model if s not in missing]
    trend = orders["F34"]
    rank = {s: i for i, s in enumerate(trend, 1)}
    b = {s: i for i, s in enumerate(model, 1)}
    rr = {s: i for i, s in enumerate(union, 1)}
    support = Counter(s for name, seq in item["routes"] if name != "n08_lightgbm" for s in set(seq))
    set42 = set(orders["F42"])
    k = len(missing.intersection(orders["F42"]))
    absent = sorted(missing, key=lambda s: (rank.get(s, 501), rr[s]))

    def reserve(lst):
        return list(dict.fromkeys(lst + scored + absent))[:500]

    return {
        "F46": reserve(absent),
        "F47": sorted(union, key=lambda s: rr[s] if s in missing else b[s])[:500],
        "F48": reserve(sorted(absent, key=lambda s: digest(encode([20261229, day, s])))[:k]),
        "F49": reserve(absent[: (500 * len(missing) + len(union) // 2) // len(union)]),
        "F50": sorted(
            orders["F42"] + [s for s in model if s not in set42], key=lambda s: support[s] < 2
        )[:500],
        "F51": sorted(
            union,
            key=lambda s: 5 * rank.get(s, 501) if s in missing else 4 * b[s] + rank.get(s, 501),
        )[:500],
        "F52": reserve([s for s in trend if s in missing]),
        "F53": reserve(sorted(absent, key=lambda s: (-support[s], rr[s]))[:k]),
    }


def fallback_source(path):
    cfg = read(path)
    base, inputs, _, _ = hybrid_source(path.with_name("recall_fusion_hybrid.json"))
    folder = ROOT / "diagnostics" / "316b412f5abca834"
    lock = read(folder / "manifest.json", cfg["parent_sha256"])
    require(
        lock["plan"] == base
        and cfg["source"] == base["source"]
        and cfg["comparison_family"] == list(FALLBACKS)
        and cfg["rules"] == FALLBACKS
        and list(lock["files"]) == list(inputs["days"]),
        "Invalid fallback plan",
    )
    return cfg, inputs, folder, lock


CONFIDENCE = {
    "F54": "原始概率",
    "F55": "概率加普通共识",
    "F56": "概率加低重叠共识（主）",
    "F57": "概率加低重叠共识与持续性",
    "F58": "概率加持续性",
}


def confidence_source(path):
    cfg = read(path)
    base, inputs, _, _ = fallback_source(path.with_name("recall_fusion_fallback.json"))
    folder = ROOT / "diagnostics" / "0c71418aceb91bc4"
    lock = read(folder / "manifest.json", cfg["parent_sha256"])
    folds = cfg["folds"]
    require(
        lock["plan"] == base
        and cfg["source"] == base["source"]
        and cfg["comparison_family"] == list(CONFIDENCE)
        and cfg["rules"] == CONFIDENCE
        and list(lock["files"]) == list(inputs["days"])
        and all(
            folds[d[:4]]["last"] <= folds[d[:4]]["cutoff"] < d[:4] + "-01-01" for d in lock["files"]
        ),
        "Invalid confidence plan",
    )
    return cfg, inputs, folder, lock


def confidence_orders(item, day):
    from itertools import combinations

    require(item["cutoff"] == f"{day[:4]}-{day[4:6]}-{day[6:]}T23:59:59+08:00", "Wrong day")
    orders, scores = item["orders"], item["scores"]
    union = orders["F01"]
    routes = {name: set(seq) for name, seq in item["routes"]}
    require(
        len(routes) == len(item["routes"]) == 9
        and "n08_lightgbm" in routes
        and set().union(*routes.values()) == set(union) == set(scores)
        and len(union) == len(scores),
        "Invalid routes",
    )
    require(all(v is None or 0 <= v <= 1 for v in scores.values()), "Invalid probability")
    del routes["n08_lightgbm"]
    votes = {s: [] for s in union}
    for name, ids in routes.items():
        for stock in ids:
            votes[stock].append(name)
    # Distance after removing the stock supported by both routes.
    distance = {}
    for a, b in combinations(routes, 2):
        n = len(routes[a] | routes[b]) - 1
        distance[a, b] = len(routes[a] ^ routes[b]) / n if n > 0 else 0
    trend = {s: (501 - i) / 500 for i, s in enumerate(orders["F34"], 1)}
    slots = orders["F51"]
    require(
        len(slots) == len(set(slots)) == min(500, len(union)) and set(slots) <= set(union),
        "Invalid F51",
    )
    values = {}
    for s in union:
        prob = scores[s]
        if prob is None:
            continue
        pairs = list(combinations(votes[s], 2))
        bonus = 0.01 * min(2, max(0, len(votes[s]) - 1))
        adj = bonus * sum(distance[pair] for pair in pairs) / len(pairs) if pairs else 0
        t = 0.02 * trend.get(s, 0)
        values[s] = (prob, prob + bonus, prob + adj, prob + adj + t, prob + t)
    result = {}
    for i, k in enumerate(CONFIDENCE):
        ranked = iter(sorted(values, key=lambda s: -values[s][i]))
        result[k] = [s if scores[s] is None else next(ranked) for s in slots]
    return result


ALLOCATION = {
    "F62": "动态配额·通路名次",
    "F63": "来源冗余惩罚·轮询",
    "F65": "概率边界·持续性保护",
    "F66": "动态配额·F51",
    "F67": "来源冗余惩罚·F51",
    "F68": "概率边界·多路保护",
}


def allocation_source(path):
    cfg = read(path)
    base, inputs, _, _ = confidence_source(path.with_name("recall_fusion_confidence.json"))
    folder = ROOT / "diagnostics" / "b6da8a388d62fa57"
    lock = read(folder / "manifest.json", cfg["parent_sha256"])
    require(
        lock["plan"] == base
        and cfg["source"] == base["source"]
        and cfg["comparison_family"] == list(ALLOCATION)
        and cfg["rules"] == ALLOCATION
        and list(lock["files"]) == list(inputs["days"]),
        "Invalid allocation plan",
    )
    return cfg, inputs, folder, lock


def allocation_orders(item, day):
    from collections import Counter

    o = item["orders"]
    union = o["F01"]
    scores = item["scores"]
    require(confidence_orders(item, day)["F54"] == o["F54"], "Wrong probability control")
    votes = {s: [] for s in union}
    for i, (_, seq) in enumerate(item["routes"]):
        for j, s in enumerate(dict.fromkeys(seq)):
            votes[s].append((j, i))
    owner = {s: min(v)[1] for s, v in votes.items()}
    masks = {s: tuple(i for _, i in v) for s, v in votes.items()}
    mass = Counter()
    for v in votes.values():
        for _, i in v:
            mass[i] += 1 / len(v)
    trend = {s: i for i, s in enumerate(o["F34"], 1)}
    model = n08_order(union, {s: v for s, v in scores.items() if v is not None})
    rank = {s: i for i, s in enumerate(model, 1)}
    extended = sorted(
        union,
        key=lambda s: (
            5 * trend.get(s, 501) if scores[s] is None else 4 * rank[s] + trend.get(s, 501)
        ),
    )
    require(extended[:500] == o["F51"], "Wrong F51")

    def quota(seq):
        counts = Counter()
        keys = {}
        for s in seq:
            i = owner[s]
            counts[i] += 1
            keys[s] = counts[i] / mass[i]
        return sorted(seq, key=keys.get)[:500]

    def diverse(seq):
        counts = Counter()
        keys = {}
        for j, s in enumerate(seq):
            m = masks[s]
            keys[s] = j + 2 * counts[m]
            counts[m] += 1
        return sorted(seq, key=keys.get)[:500]

    slots = o["F51"]
    k = sum(scores[s] is not None for s in slots)
    scored = [s for s in model if scores[s] is not None]

    def protect(key):
        if k == 0 or k == len(scored):
            return list(o["F54"])
        cut = scores[scored[k - 1]]
        inner = [s for s in scored if scores[s] > cut + 0.005]
        band = [s for s in scored if cut - 0.005 <= scores[s] <= cut + 0.005]
        it = iter(inner + sorted(band, key=key))
        return [s if scores[s] is None else next(it) for s in slots]

    return {
        "F62": quota(union),
        "F63": diverse(union),
        "F65": protect(lambda s: trend.get(s, 501)),
        "F66": quota(extended),
        "F67": diverse(extended),
        "F68": protect(lambda s: -sum(item["routes"][i][0] != "n08_lightgbm" for i in masks[s])),
    }


def freeze_hybrids(path):
    import gzip

    allocation = read(path).get("policy") == "allocation"
    confidence = read(path).get("policy") == "confidence"
    fallback = read(path).get("policy") == "fallback"
    cfg, _, folder, lock = (
        allocation_source
        if allocation
        else confidence_source
        if confidence
        else fallback_source
        if fallback
        else hybrid_source
    )(path)
    controls = ("F00", "F01", "F02", "F34", "F37", "F42") if fallback else tuple(lock["pools"])
    if allocation:
        controls = ("F00", "F01", "F02", "F34", "F37", "F51", "F54")
    code = digest(Path(__file__).read_bytes())
    uid = digest(encode([cfg, code]))
    dest = ROOT / "diagnostics" / uid[:16]
    require(not dest.exists(), "Already frozen")
    stage = ROOT / "staging" / uuid.uuid4().hex
    stage.mkdir(parents=True)

    def process(day):
        raw = (folder / (day + ".json.gz")).read_bytes()
        require(digest(raw) == lock["files"][day], "Changed F37 source")
        item = json.loads(gzip.decompress(raw))
        extra = (
            allocation_orders(item, day)
            if allocation
            else confidence_orders(item, day)
            if confidence
            else fallback_orders(item, day)
            if fallback
            else hybrid_orders(item)
        )
        item["orders"] = {**{k: item["orders"][k] for k in controls}, **extra}
        blob = gzip.compress(encode(item), compresslevel=1, mtime=0)
        (stage / (day + ".json.gz")).write_bytes(blob)
        return day, digest(blob)

    files = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for d, h in pool.map(process, lock["files"]):
            files[d] = h
            if len(files) % 300 == 0:
                print(d, len(files), flush=True)
    pools = {
        **{k: lock["pools"][k] for k in controls},
        **{k: digest(encode([uid, k])) for k in cfg["comparison_family"]},
    }
    write(
        stage / "manifest.json",
        {**lock, "id": uid, "code": code, "plan": cfg, "pools": pools, "files": files},
    )
    stage.rename(dest)
    print(dest, flush=True)
