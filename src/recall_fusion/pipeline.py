"""Read-only historical fusion. F334 uses only lagged mature outcomes for historical scoring."""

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
from recall_fusion import recall_fusion_f51_model_trend as f51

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
    return _catalog_snapshot(path, cfg, validate, early=early)


def _catalog_snapshot(path, cfg, validate, *, early=None, aliases=None):
    conf = path.parent / cfg["recall_config"]
    recall = read(conf)["recall_pipeline"]
    require(cfg["budget"] <= recall["max_merged_candidates"], "Budget mismatch")
    routes = [normalize_recall_release(f) for f in recall["factors"]]
    specs = [f for f in routes if f.get("status") == "published"]
    names = [f["name"] for f in specs]
    require(names and len(set(names)) == len(names), "Invalid routes")
    # Published F334 replays keep their original channel order as recall grows.
    if cfg.get("policy") == "F334" and "input_routes" in cfg:
        frozen = cfg["input_routes"]
        # 仅冻结回放允许读取明确归档的旧发布版本，仍校验目录、清单版本和日文件。
        specs = []
        for route in routes:
            if route["name"] not in frozen:
                continue
            if route.get("status") == "published":
                specs.append(route)
            elif route.get("release") and route.get("archived_fusion_version") == route["version"]:
                specs.append(dict(route, status="published"))
        names = [spec["name"] for spec in specs]
        require(names == frozen and len(names) == 10, "Invalid F334 input routes")
    root = (conf.parent / recall["baseline_catalog_root"]).resolve()
    if early is not None:
        old = read(root / "catalog.eight_routes.json", early["catalog_sha256"])
        # 旧八路回放严格按冻结清单取数，后续发布的通路不追溯加入。
        specs = [f for f in specs if f["name"] in old["routes"]]
        names = [f["name"] for f in specs]
        require(names == list(old["routes"]) and len(names) == 8, "Unexpected early route set")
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
    if aliases is None:
        aliases = read(path.parent / cfg["identity_manifest"])
    require(
        all(re.fullmatch("[0-9]{6}", s) for s in [*aliases, *aliases.values()]), "Invalid alias"
    )
    catalog_meta = read(root / "catalog.json")
    catalog = catalog_meta["routes"]
    if cfg.get("policy") == "F334":
        require(
            catalog_meta.get("status") == "complete"
            and set(names).issubset(catalog)
            and ("input_routes" in cfg or len(names) == len(catalog)),
            "Incomplete F334 catalog",
        )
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
        "merged_cap": recall["max_merged_candidates"],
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
        if cfg.get("policy") == "F334":
            require(
                folder == (root / "routes" / name) and m.get("limit") == 150,
                f"Invalid F334 route {name}",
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
    if validate is None:
        # F334 读取每份 CSV 时同步校验摘要，避免对同一文件做两遍磁盘读取。
        require(cfg.get("policy") == "F334", "Catalog validator required")
        return inputs, paths, aliases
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


def _route_rows(inputs, paths, aliases, day):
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


def source_day(inputs, paths, aliases, day):
    result = _route_rows(inputs, paths, aliases, day)
    return restrict_input(result, inputs.get("merged_cap", 800))


def restrict_input(routes, cap):
    """先按原始名次轮询截取融合输入，保留入池证券在各路的全部来源和原始名次。"""
    lists = {name: [r[1] for r in records] for name, records in routes.items()}
    allowed = set(round_robin_candidates(lists, lists, cap))
    return {name: [r for r in records if r[1] in allowed] for name, records in routes.items()}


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
                top = [
                    ids[k]
                    for k in model.top_candidates(symbols[i:j], values, inputs["limit"])
                    if ids[k] in item["orders"]["F01"]
                ]
                require(top == dict(item["routes"])[model.ROUTE], f"N08 selection mismatch {day}")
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


def _archive_keys(union, model_order, trend_order, scores):
    """仅复核旧实验归档的排序键，历史归档不含完整原始窗口。不可作为新策略入口。"""
    trend = {s: i for i, s in enumerate(trend_order, 1)}
    # F34 最多给出 500 名，未上榜按第 501 名。缺模型分时完全依赖趋势。
    keys = {
        s: 5 * trend.get(s, 501) if scores[s] is None else 4 * i + trend.get(s, 501)
        for i, s in enumerate(model_order, 1)
    }
    # 同分沿用当日去重并集 F01 的原始顺序。
    return sorted(union, key=keys.get), keys


def f51_csv(day, item):
    stamp = datetime.strptime(day, "%Y%m%d").date().isoformat()
    require(item["cutoff"] == stamp + "T23:59:59+08:00", "Wrong F51 date")
    orders = item["orders"]
    union = orders["F01"]
    scores = item["scores"]
    require(len(union) == len(scores) and set(scores) == set(union), "Wrong F51 universe")
    model = n08_order(union, {s: p for s, p in scores.items() if p is not None})
    ordered, keys = _archive_keys(union, model, orders["F34"], scores)
    chosen = ordered[:500]
    require(chosen == orders["F51"], "F51 ranking mismatch")
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(HEADER)
    for rank, s in enumerate(chosen, 1):
        require(re.fullmatch("[0-9]{6}", s), "Bad F51 ID")
        writer.writerow([stamp, s, "F51", "published", "1.0.0", -keys[s], rank, "long"])
    return stream.getvalue().encode("utf-8-sig")


def early_order(routes, previous):
    """历史缺分时仍由独立 F51 在原始通路上计算。"""
    union = list(dict.fromkeys(row[1] for rows in routes.values() for row in rows))
    order, _ = f51.fuse_day(union, routes, dict.fromkeys(union), previous)
    previous.append(set(union))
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


def _f334_pool(routes):
    """按原始名次轮询，去重后保留入池股在全部通路的最佳原始名次。"""
    import numpy as np

    lists = {name: [row[1] for row in rows] for name, rows in routes.items()}
    pool = round_robin_candidates(lists, lists, 800)
    require(len(pool) == 800, "F334 requires 800 distinct candidates")
    index = {sid: j for j, sid in enumerate(pool)}
    ranks = np.full((len(routes), len(pool)), 151, dtype=np.int16)
    for i, rows in enumerate(routes.values()):
        for rank, sid, _, _ in rows:
            if sid in index:
                j = index[sid]
                ranks[i, j] = min(rank, ranks[i, j])
    return pool, ranks


def _f334_month(raw, aliases):
    """读取召回层 N-08 全市场概率，按月内交易日切片，不用 Top150 分数代替。"""
    import numpy as np

    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        days, offsets, symbols, values = (data[k] for k in ("d", "c", "s", "v"))
    require(
        len(offsets) == len(days) + 1
        and offsets[0] == 0
        and offsets[-1] == len(values) == len(symbols)
        and (np.diff(offsets) > 0).all()
        and len(set(days)) == len(days),
        "Invalid N-08 offsets",
    )
    result = {}
    for i, day in enumerate(days):
        lo, hi = offsets[i : i + 2]
        scores = {aliases.get(s, s): v for s, v in zip(symbols[lo:hi], values[lo:hi])}
        require(len(scores) == hi - lo, f"Duplicate N-08 identity {day}")
        result[day.replace("-", "")] = scores
    return result


def _f334_bars(root, day, pool, hashes):
    """只读当日量价和流动性列，按证券 ID 对齐，保留缺失值。"""
    import numpy as np
    import pyarrow.parquet as pq

    parts = []
    for name, columns in (
        ("daily", "open close high low volume amount"),
        ("liquidity", "realized_var rv_up rv_down concentration zero_fraction"),
    ):
        raw = (root / day[:6] / day / (name + ".parquet")).read_bytes()
        hashes[day + name] = digest(raw)
        table = pq.read_table(
            io.BytesIO(raw),
            columns=["trade_date", "security_id", *columns.split()],
            use_threads=False,
        )
        frame = table.to_pandas(use_threads=False).set_index("security_id")
        require(
            frame.index.is_unique and not frame.empty and frame.pop("trade_date").eq(day).all(),
            f"Invalid {name} {day}",
        )
        parts.append(frame.reindex(pool).to_numpy(dtype=np.float32))
    return np.column_stack(parts)


def _f334_inputs(path, cfg):
    """从正式召回目录逐日构造 F334 张量。历史命中只送至 T-7。"""
    import numpy as np
    from backtest.recall_pipeline.fusion_report import _labels

    features = (path.parent / cfg["feature_dataset"]).resolve()
    plan = {
        **cfg,
        "start": cfg["history_start"],
        "calendar_manifest": str(features / "metadata/calendar.csv"),
    }
    dataset = path.parent / cfg["history_dataset"]
    aliases = read(dataset)["symbol_aliases"]
    require(digest(encode(aliases)) == cfg["aliases_sha256"], "Wrong F334 aliases")
    inputs, paths, aliases = _catalog_snapshot(path, plan, None, aliases=aliases)
    days = list(inputs["days"])
    require(
        inputs["limit"] == 150
        and inputs["merged_cap"] == 800
        and len(paths) == 10
        and "n08_lightgbm" in paths,
        "Invalid F334 route configuration",
    )
    start = days.index(cfg["start"].replace("-", ""))
    require(start >= 762, "Insufficient F334 history")
    catalog = next(iter(paths.values())).parents[2]
    n = len(days)
    ranks = np.empty((n, 10, 800), np.int16)
    symbols = np.empty((n, 800), np.int32)
    bars = np.empty((n, 800, 11), np.float32)
    prob = np.empty((n, 800), np.float64)
    hits = np.empty((n - 7, 800), np.int8)
    hashes = {
        "history": digest(dataset.read_bytes()),
        "calendar": inputs["calendar"],
        "aliases": inputs["aliases"],
        "routes": {k: v["manifest"] for k, v in inputs["routes"].items()},
        "order": inputs["ordered_routes"],
    }
    # 每个信号日只消费前七个交易日及以前的五日结果；当期标签不参与入池。
    history = _labels(
        dataset, days[:-7], inputs["aliases"], {d: days[i + 5] for i, d in enumerate(days[:-7])}
    )
    month = None
    for i, day in enumerate(days):
        if month != day[:6]:
            month = day[:6]
            raw = (catalog / "inference" / (month + ".npz")).read_bytes()
            hashes[month] = digest(raw)
            probabilities = _f334_month(raw, aliases)
        routes = _route_rows(inputs, paths, aliases, day)
        pool, ranks[i] = _f334_pool(routes)
        symbols[i] = pool
        bars[i] = _f334_bars(features / "features", day, pool, hashes)
        prob[i] = [probabilities[day].get(s, np.nan) for s in pool]
        if i >= 7:
            dt, _, targets, reason = next(history)
            require(dt == days[i - 7] and not reason, f"Missing mature history {dt}")
            hits[i - 7] = [f"{s:06d}" in targets for s in symbols[i - 7]]
        if i % 100 == 0 or i == n - 1:
            print("F334", i + 1, n, day, flush=True)
    return days[start:], start, ranks, symbols, prob, bars, hits, hashes


def _export_f334(path, cfg):
    """直接从十路日文件重建并核验已发布结果。"""
    from tempfile import TemporaryDirectory
    import numpy as np
    from recall_fusion import recall_fusion_f334_direct_score as direct

    require(
        cfg.get("recall_fusion_published") is True
        and cfg["mode"] == "historical_replay"
        and cfg["version"] == "1.0.0"
        and cfg["budget"] == 500
        and cfg["input_budget"] == 800
        and cfg["source"] == "baseline_catalog"
        and "status" not in cfg,
        "Invalid F334 release",
    )
    days, start, ranks, symbols, prob, bars, hits, hashes = _f334_inputs(path, cfg)
    order, scores = direct.fuse(ranks, symbols, prob, bars, hits, start=start, return_scores=True)
    require(np.isfinite(scores).all(), "Invalid F334 scores")
    dest = ROOT / "pools" / "F334_v1.0.0"
    dest.parent.mkdir(parents=True, exist_ok=True)
    files = {}
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        (stage / "holdings").mkdir()
        for i, day in enumerate(days):
            stamp = datetime.strptime(day, "%Y%m%d").date().isoformat()
            buf = io.StringIO(newline="")
            writer = csv.writer(buf)
            writer.writerow(HEADER)
            for rank, j in enumerate(order[i], 1):
                writer.writerow(
                    [
                        stamp,
                        f"{symbols[start + i, j]:06d}",
                        "F334",
                        "published",
                        cfg["version"],
                        scores[i, j],
                        rank,
                        "long",
                    ]
                )
            name = day + ".csv"
            content = buf.getvalue().encode("utf-8-sig")
            files[name] = digest(content)
            if dest.exists():
                require(
                    (dest / "holdings" / name).read_bytes() == content,
                    f"Changed F334 holdings {name}",
                )
            else:
                (stage / "holdings" / name).write_bytes(content)
        manifest = {
            **cfg,
            "status": "published",
            "pool_id": "F334_v1.0.0",
            "files": files,
            "score": "direct fusion score",
            "inputs": digest(encode(hashes)),
            "strategy_sha256": digest(Path(direct.__file__).read_bytes()),
        }
        require(digest(encode(files)) == cfg["holdings_sha256"], "F334 output differs from release")
        if dest.exists():
            previous = read(dest / "manifest.json")
            # 首次迁移保留原发布清单和核查副本。逐字节相同才接受已有输出。
            require(
                (
                    previous == manifest
                    or (
                        digest((dest / "manifest.json").read_bytes())
                        == cfg["legacy_manifest_sha256"]
                        and previous["files"] == files
                    )
                )
                and {f.name for f in (dest / "holdings").glob("*.csv")} == set(files),
                "Changed F334 export",
            )
        else:
            write(stage / "manifest.json", manifest)
            stage.rename(dest)
    return dest


def export_holdings(path):
    import gzip
    from tempfile import TemporaryDirectory

    cfg = read(path)
    if cfg.get("policy") == "F334":
        return _export_f334(path, cfg)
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
        "F51": _archive_keys(union, model, trend, item["scores"])[0][:500],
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
    extended, _ = _archive_keys(union, model, o["F34"], scores)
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
    # F51 排序逻辑独立维护，冻结身份同时绑定策略源码。
    code = digest(encode([digest(Path(path).read_bytes()) for path in (__file__, f51.__file__)]))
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


TEN_ROUTE_RULES = {
    "F69": "board",
    "F70": "volatility",
    "F71": "missing_support",
    "F72": "board_volatility",
    "F73": "combined",
}


def ten_route_orders(item, day, features):
    """在十路 F51 原名额内分别检验板块、波动和缺分来源，不访问标签。"""
    require(item["cutoff"] == f"{day[:4]}-{day[4:6]}-{day[6:]}T23:59:59+08:00", "Wrong day")
    orders, scores = item["orders"], item["scores"]
    universe, slots = orders["F01"], orders["F51"]
    routes = {name: set(ids) for name, ids in item["routes"]}
    require(
        len(routes) == len(item["routes"]) == 10
        and set().union(*routes.values()) == set(scores) == set(universe)
        and len(universe) == len(scores) <= 800
        and len(slots) == len(set(slots)) == min(500, len(universe))
        and set(slots) <= set(universe),
        "Invalid ten-route input",
    )
    active = [s for s in universe if scores[s] is not None]
    missing = [s for s in universe if scores[s] is None]
    require(
        all(0 <= scores[s] <= 1 and s in features and 0 <= features[s][1] <= 1 for s in active),
        "Wrong daily features",
    )
    # 板块用当日原始代码识别，不用历史别名映射后的证券 ID。
    board = {}
    volatility = {}
    for s in active:
        symbol, vol = features[s]
        board[s] = 0.03 if symbol.startswith(("300", "301", "688", "689")) else 0
        volatility[s] = 0.04 * (vol - 0.5)

    # 缺分股没有可比概率，只在原缺分名额中比较来源，平分沿用 F34 和并集顺序。
    support = routes["n12_h1_range_expansion"] | routes["n13_5258_tail"]
    trend = {s: i for i, s in enumerate(orders["F34"])}
    fallback = sorted(missing, key=lambda s: (s not in support, trend.get(s, 500)))
    results = {}
    for policy in TEN_ROUTE_RULES:

        def value(s):
            return (
                scores[s]
                + (board[s] if policy in ("F69", "F72", "F73") else 0)
                + (volatility[s] if policy in ("F70", "F72", "F73") else 0)
            )

        ranked = iter(sorted(active, key=value, reverse=True))
        reserve = iter(fallback)
        selected = []
        for s in slots:
            if scores[s] is None:
                selected.append(next(reserve) if policy in ("F71", "F73") else s)
            else:
                selected.append(s if policy == "F71" else next(ranked))
        results[policy] = selected
    return results


SCORE_HISTORY_RULES = {
    "F74": "smooth_5",
    "F75": "smooth_20",
    "F76": "acceleration_5",
    "F77": "floor_5",
    "F78": "stable_20",
    "F79": "sustained_turn",
}


def score_history_orders(item, day, history):
    """仅用逐日冻结的 N-08 市场分位。history 按交易日升序，末行为 T。"""
    require(item["cutoff"] == f"{day[:4]}-{day[4:6]}-{day[6:]}T23:59:59+08:00", "Wrong day")
    dates = [d for d, _ in history]
    require(
        dates == sorted(set(dates)) and 1 <= len(dates) <= 21 and dates[-1] == day,
        "Invalid score history",
    )
    orders, scores = item["orders"], item["scores"]
    u, slots = orders["F01"], orders["F51"]
    require(
        len(u) == len(set(u)) == len(scores) <= 800
        and set(u) == set(scores)
        and len(slots) == len(set(slots)) == min(500, len(u))
        and set(slots) <= set(u),
        "Invalid F51 inputs",
    )
    # 每日按当年模型计算分位，跨年也不对历史重打分。缺历史时该项退回当日值。
    values = {}
    for s in u:
        if scores[s] is None:
            continue
        series = [row.get(s) for _, row in history]
        x = series[-1]
        require(
            x is not None and all(v is None or 0 <= v <= 1 for v in series),
            "Invalid daily percentile",
        )
        short = series[-6:-1]
        long = series[:-1]
        if len(short) != 5 or None in short:
            short = [x] * 5
        if len(long) != 20 or None in long:
            long = [x] * 20
        a, b = sum(short) / 5, sum(long) / 20
        spread = math.sqrt(sum((v - b) ** 2 for v in long) / 20)
        values[s] = (
            0.7 * x + 0.3 * a,
            0.7 * x + 0.3 * b,
            x + 0.3 * (x - a),
            0.7 * x + 0.3 * min(short),
            x - 0.3 * spread,
            x + 0.3 * (a - b) if len(series) == 21 and None not in series else x,
        )
    # 保留缺分股的位置，分数相同按完整输入的先后次序。
    result = {}
    for i, policy in enumerate(("F54", *SCORE_HISTORY_RULES)):
        order = iter(
            sorted(values, key=lambda s: scores[s] if not i else values[s][i - 1], reverse=True)
        )
        result[policy] = [s if scores[s] is None else next(order) for s in slots]
    return result


PRICE_VOLUME_RULES = {
    "F80": "low_amount",
    "F81": "low_price",
    "F82": "price_impact",
    "F83": "overnight_strength",
    "F84": "intraday_strength",
    "F85": "three_day_reversal",
    "F86": "range_per_amount",
    "F87": "low_amount_reversal",
}


def price_volume_orders(item, day, history, factors):
    """把十路池内当日量价分位加到 F75。缺分位置不动，禁止用评价有效性补位。"""
    import numpy as np

    require(item["cutoff"] == f"{day[:4]}-{day[4:6]}-{day[6:]}T23:59:59+08:00", "Wrong day")
    dates = [d for d, _ in history]
    require(
        dates == sorted(set(dates)) and 1 <= len(dates) <= 21 and dates[-1] == day,
        "Invalid score history",
    )
    u = item["orders"]["F01"]
    slots = item["orders"]["F51"]
    scores = item["scores"]
    require(
        set(u) == set(scores) == set(factors)
        and len(u) == len(scores) <= 800
        and len(slots) == len(set(slots)) == min(500, len(u))
        and set(slots) <= set(u),
        "Invalid universe",
    )
    active = [s for s in u if scores[s] is not None]
    if not active:
        return {key: slots.copy() for key in ("F75", *PRICE_VOLUME_RULES)}
    base = []
    for s in active:
        series = [row.get(s) for _, row in history]
        x = series[-1]
        require(
            x is not None and all(v is None or 0 <= v <= 1 for v in series),
            "Invalid daily percentile",
        )
        mean = sum(series[:-1]) / 20 if len(series) == 21 and None not in series else x
        base.append(0.7 * x + 0.3 * mean)
    matrix = np.asarray([factors[s] for s in active])
    require(
        matrix.shape == (len(active), 12) and ((matrix >= 0) & (matrix <= 1)).all(),
        "Invalid factor percentiles",
    )
    # 固定列序分别为低成交额、低价、振幅、价格冲击、隔夜优势、日内优势、反转等。
    amount, price, amplitude, impact, gap, intra, _, reversal = matrix.T[:8]
    adjustments = (
        np.zeros(len(active)),
        amount,
        price,
        impact,
        gap,
        intra,
        reversal,
        (amount + amplitude) / 2,
        (amount + reversal) / 2,
    )
    result = {}
    for name, adjustment in zip(("F75", *PRICE_VOLUME_RULES), adjustments):
        indices = iter(np.argsort(-(base + 0.35 * adjustment), kind="stable"))
        result[name] = [s if scores[s] is None else active[next(indices)] for s in slots]
    return result


def availability_orders(item, day, history, factors):
    """对比缺分股的去留和量价代理。只在 T 日池内排序，不使用未来有效性。"""
    import numpy as np

    control = price_volume_orders(item, day, history, factors)
    u = item["orders"]["F01"]
    k = len(control["F75"])
    if not k:
        return {name: [] for name in ("F75", "F86", *AVAILABILITY_RULES)}
    scored, observed, smooth, amount, amplitude = _path_inputs(item, history, factors)
    proxy = (amplitude + amount) / 2
    mixed = smooth + 0.35 * proxy
    matrix = np.asarray([factors[s] for s in u])
    intra, rev, rev3 = matrix.T[5:8]
    result = {"F75": control["F75"], "F86": control["F86"]}
    for name, score in zip(
        AVAILABILITY_RULES,
        (
            np.where(scored, mixed, -1),
            np.where(scored, mixed, 2),
            np.where(scored, mixed, 0.5 + 0.35 * proxy),
            np.where(scored, mixed, np.where(observed, 0.6 + 0.35 * proxy, -1)),
            np.where(scored, mixed, np.where(observed, 0.4 + 0.7 * amplitude, -1)),
            np.where(scored, smooth + 0.15 * amplitude, -1),
            np.where(scored, smooth + 0.12 * (amplitude + rev), -1),
            np.where(scored, smooth + 0.1 * (amplitude + rev3 + intra), -1),
        ),
    ):
        result[name] = [u[i] for i in np.argsort(-score, kind="stable")[:k]]
    return result


AVAILABILITY_RULES = {
    "F88": "scored_first",
    "F89": "missing_first",
    "F90": "neutral_missing",
    "F91": "observed_proxy",
    "F92": "amplitude_proxy",
    "F93": "scored_range",
    "F94": "scored_range_reversal",
    "F95": "scored_range_reversal_intra",
}


ASYMMETRY_RULES = {
    "F96": "upper_discount",
    "F97": "downside_recovery",
    "F98": "range_asymmetry",
    "F99": "late_recovery",
    "F100": "exhaustion",
    "F101": "risk_switch",
    "F102": "breadth_switch",
    "F103": "stress_mix",
}


def asymmetry_orders(item, day, history, factors):
    """检验上影压力、下探修复与市场状态。只在 T 日池内排序，不使用未来有效性。"""
    import numpy as np

    control = availability_orders(item, day, history, factors)
    u = item["orders"]["F01"]
    k = len(control["F75"])
    if not k:
        return {name: [] for name in ("F75", "F91", *ASYMMETRY_RULES)}
    current = history[-1][1]
    scored = np.array([item["scores"][s] is not None for s in u])
    x = np.array([current[s] if ok else 0.5 for s, ok in zip(u, scored)])
    smooth = x.copy()
    if len(history) == 21:
        for i, s in enumerate(u):
            if scored[i] and all(s in row for _, row in history):
                smooth[i] = 0.7 * x[i] + 0.015 * sum(row[s] for _, row in list(history)[:-1])
    matrix = np.asarray([factors[s] for s in u])
    require(matrix.shape == (len(u), 12) and ((matrix >= 0) & (matrix <= 1)).all(), "Invalid proxy")
    # 收益门槛以次日最高价为起点，检验过去冲高回落能否区分后续命中。
    amount, _, amplitude, _, _, _, _, _, rev5, upper, lower, close_pos = matrix.T
    observed = (np.abs(matrix[:, :6] - 0.5) > 1e-5).any(axis=1)
    base = np.where(scored, smooth, np.where(observed, 0.6, -1)) + 0.175 * (amount + amplitude)
    # 只用当日已有模型输出判断市况，不读取未来交易日和已实现命中。
    prob = [v for v in item["scores"].values() if v is not None]
    risk = 1 if prob and np.median(prob) >= 0.18 else -1
    breadth = 1 if np.mean(x >= 0.8) >= 0.4 else -1
    tail = lower - upper
    result = {k: control[k] for k in ("F75", "F91")}
    for name, delta in zip(
        ASYMMETRY_RULES,
        (
            0.2 * (amplitude - upper),
            0.2 * (lower - amplitude),
            0.15 * tail,
            0.15 * (close_pos + rev5 - 1),
            0.15 * (rev5 - upper),
            0.25 * risk * (amplitude - 0.5),
            0.2 * breadth * (rev5 - 0.5),
            0.12 * (tail + risk * (amplitude - 0.5) + breadth * (rev5 - 0.5)),
        ),
    ):
        result[name] = [u[i] for i in np.argsort(-(base + delta), kind="stable")[:k]]
    return result


def path_percentiles(window):
    """按截至 T 的 65 日行情计算 60 个已结束的五日路径，仅使用池内相对位置。"""
    import numpy as np
    import pandas as pd

    require(window.ndim == 3 and window.shape[::2] == (65, 6), "Invalid price history")
    _, high, _, close, amount, adj = window.transpose(2, 0, 1)
    price = close * adj
    # 路径起点是历史最高买价，终点最晚为 T。停牌或缺失的路径不计入。
    path = price[5:] / (high[1:-4] * adj[1:-4]) - 1
    valid = np.isfinite(path)
    for i in range(1, 6):
        valid &= np.isfinite(price[i : i + 60])
    wins = path > 0.03

    def mean(x, mask, minimum):
        n = mask.sum(axis=0)
        return np.where(n >= minimum, np.where(mask, x, 0).sum(axis=0) / np.maximum(n, 1), np.nan)

    def rank(x):
        ok = np.isfinite(x)
        out = np.full(len(x), 0.5)
        if ok.any():
            out[ok] = (pd.Series(x[ok]).rank(method="average").to_numpy() - 0.5) / ok.sum()
        return out

    # 按 T 日池内股票的历史表现划分冷淡期，区分独立走强与随市场同步波动。
    market = mean(wins.T, valid.T, 20)
    weak = valid & (market[:, None] < 0.15)
    ret = price[1:] / price[:-1] - 1
    relative = ret - mean(ret.T, np.isfinite(ret.T), 20)[:, None]
    upside = mean(np.maximum(relative, 0) ** 2, np.isfinite(relative), 48)
    downside = mean(np.minimum(relative, 0) ** 2, np.isfinite(relative), 48)
    # 历史放量后四日跟随强度，成交基准只用该历史日之前的十日。
    baseline = np.lib.stride_tricks.sliding_window_view(amount[:60], 10, axis=0).mean(axis=-1)
    surge = amount[10:61] > 1.25 * baseline
    factors = (
        mean(wins, valid, 45),
        mean(wins, weak, 10),
        upside,
        upside / (downside + 1e-6),
        mean(np.clip(path[9:], -0.15, 0.15), valid[9:] & surge, 6),
        mean(wins[-20:], valid[-20:], 15) - mean(wins[:-20], valid[:-20], 30),
    )
    return np.column_stack([rank(x) for x in factors])


def _path_inputs(item, history, factors):
    """复用 F91 的缺分规则和过去评分，调用前由控制组校验时点和候选池。"""
    import numpy as np

    u = item["orders"]["F01"]
    current = history[-1][1]
    scored = np.array([item["scores"][s] is not None for s in u])
    x = np.array([current[s] if ok else 0.5 for s, ok in zip(u, scored)])
    smooth = x.copy()
    if len(history) == 21:
        for i, s in enumerate(u):
            if scored[i] and all(s in row for _, row in history):
                smooth[i] = 0.7 * x[i] + 0.015 * sum(row[s] for _, row in list(history)[:-1])
    matrix = np.asarray([factors[s] for s in u])
    require(matrix.shape == (len(u), 12) and ((matrix >= 0) & (matrix <= 1)).all(), "Invalid proxy")
    amount, _, amplitude = matrix.T[:3]
    # 量价窗口缺失时，缓存以中性分位填充。不得按次日能否交易补位。
    observed = (np.abs(matrix[:, :6] - 0.5) > 1e-5).any(axis=1)
    return scored, observed, smooth, amount, amplitude


PATH_RULES = {
    "F104": "five_day_frequency",
    "F105": "weak_pool_frequency",
    "F106": "upside_semivariance",
    "F107": "directional_balance",
    "F108": "surge_follow_through",
    "F109": "frequency_change",
    "F110": "path_rescue",
    "F111": "upside_rescue",
}


def path_orders(item, day, history, factors, paths):
    """从过去行情计算路径强度。直接融合和独立补选均不使用未来标签。"""
    import numpy as np

    control = availability_orders(item, day, history, factors)
    u = item["orders"]["F01"]
    k = len(control["F91"])
    require(set(paths) == set(u), "Path identity mismatch")
    if not k:
        return {key: [] for key in ("F91", "F92", "F97", *PATH_RULES)}
    scored, observed, smooth, amount, amplitude = _path_inputs(item, history, factors)
    base = np.where(scored, smooth, np.where(observed, 0.6, -1)) + 0.175 * (amount + amplitude)
    matrix = np.asarray([paths[s] for s in u])
    require(matrix.shape == (len(u), 6) and ((matrix >= 0) & (matrix <= 1)).all(), "Bad path")

    def take(values):
        return [u[i] for i in np.argsort(-values, kind="stable")[:k]]

    lower = np.array([factors[s][10] for s in u])
    result = {key: control[key] for key in ("F91", "F92")}
    result["F97"] = take(base + 0.2 * (lower - amplitude))
    for key, signal in zip(PATH_RULES, matrix.T):
        result[key] = take(base + 0.2 * (signal - 0.5))
    # 保留 F91 前 470 个名额，剩余最多 30 个按独立证据竞争，允许原尾部留任。
    freq, weak, upside, balance, surge, change = matrix.T
    for key, signal in (
        ("F110", (freq + weak + surge) / 3),
        ("F111", (upside + balance + change) / 3),
    ):
        keep = control["F91"][:470]
        fixed = set(keep)
        rest = [u[i] for i in np.argsort(-signal, kind="stable") if u[i] not in fixed]
        result[key] = keep + rest[: k - len(keep)]
    return result


PAIR_RULES = {
    "F112": "path_confirmation",
    "F113": "weak_and_surge",
    "F114": "fresh_score",
    "F115": "drawdown_repair",
    "F116": "range_repricing",
    "F117": "tail_defence",
    "F118": "agreement",
    "F119": "protected_agreement",
    "F120": "all_route_consensus",
    "F121": "best_route_rank",
}


def _select_swaps(base, selected, evidence, protect, limit):
    """比较换入和换出双方。优先挑战综合分最低的尾部，证据不足时保留原股。"""
    import numpy as np

    eligible = np.ones(len(base), dtype=bool)
    eligible[selected] = False
    value = base + 0.30 * evidence
    incoming = np.flatnonzero(eligible & (evidence >= 0.65))
    outgoing = selected[-80:]
    outgoing = outgoing[(~protect[outgoing]) & (evidence[outgoing] <= 0.45)]
    incoming = incoming[np.argsort(-value[incoming], kind="stable")]
    outgoing = outgoing[np.argsort(value[outgoing], kind="stable")]
    pairs = []
    for add, drop in zip(incoming[:limit], outgoing[:limit]):
        if value[add] - value[drop] < 0.04:
            break
        pairs.append((add, drop))
    return pairs


def _rule_pairs(rules, values):
    """Pair each rule with one signal, rejecting length mismatches on Python 3.9 too."""
    require(len(rules) == len(values), "Rule and signal counts differ")
    return zip(rules, values)


def pair_orders(item, day, history, factors, paths):
    """从 F104 出发，用同日独立证据审查后 80 位，最多替换 30 只。"""
    import numpy as np

    controls = path_orders(item, day, history, factors, paths)
    result = {k: controls[k] for k in ("F104", "F91", "F92")}
    u = item["orders"]["F01"]
    if len(u) <= 500:
        return {**result, **{k: result["F104"].copy() for k in PAIR_RULES}}
    scored, observed, smooth, amount, amplitude = _path_inputs(item, history, factors)
    freq, weak, upside, balance, surge, change = np.asarray([paths[s] for s in u]).T
    matrix = np.asarray([factors[s] for s in u])
    reversal, lower, position = matrix.T[[8, 10, 11]]
    base = np.where(scored, smooth, np.where(observed, 0.6, -1))
    base = base + 0.175 * (amount + amplitude) + 0.2 * (freq - 0.5)
    selected = np.argsort(-base, kind="stable")[:500]
    require([u[i] for i in selected] == result["F104"], "F104 mismatch")
    current = np.array([history[-1][1].get(s, 0.5) for s in u])
    shared = set(result["F91"]).intersection(result["F92"])
    protected = np.array([s in shared for s in u])
    signals = (
        (freq + weak + surge) / 3,
        (weak + surge) / 2,
        (current + change) / 2,
        (reversal + position + lower) / 3,
        (upside + amount + lower) / 3,
        (balance + freq) / 2,
    )
    consensus = np.mean(np.asarray(signals) > 0.5, axis=0)
    for key, evidence in _rule_pairs(list(PAIR_RULES)[:8], (*signals, consensus, consensus)):
        protect = protected if key == "F119" else np.zeros(len(u), dtype=bool)
        swaps = _select_swaps(base, selected, evidence, protect, 30)
        # 保持未被替换的股票顺序。新股占用被替换股票的原位置。
        replace = {drop: add for add, drop in swaps}
        result[key] = [u[replace.get(i, i)] for i in selected]
    # 全输入重排。两种策略共享原始路内名次，平分沿用 F01 顺序。
    routes = item["routes"]
    require(len(routes) == len(dict(routes)) == 10, "Missing routes")
    count, total, best = np.zeros((3, len(u)))
    index = {symbol: i for i, symbol in enumerate(u)}
    for _, names in routes:
        names = list(dict.fromkeys(names))
        for rank, symbol in enumerate(names):
            if symbol in index:
                i = index[symbol]
                value = 1 - rank / max(1, len(names) - 1)
                count[i] += 1
                total[i] += value
                best[i] = max(best[i], value)
    for key, score in (
        ("F120", count / 10 + 0.25 * total / 10 + 0.10 * base),
        ("F121", best + 0.08 * count / 10 + 0.04 * base),
    ):
        result[key] = [u[i] for i in np.argsort(-score, kind="stable")[:500]]
    return result


HISTORY_BIN_RULES = {
    "F122": "score_conditioned_price_volume",
    "F123": "score_conditioned_route",
    "F124": "historical_security",
    "F125": "combined_history",
    "F126": "price_volume_only",
    "F127": "regime_path",
}


def fusion_bins(item, factors, paths):
    """把当天冻结分数、路由和量价分位离散化。用单独一档标记缺分。"""
    import numpy as np

    u = item["orders"]["F01"]
    scores = np.asarray([item["scores"][s] for s in u], dtype=float)
    ranked = np.sort(scores[np.isfinite(scores)])
    decile = np.where(
        np.isfinite(scores), np.searchsorted(ranked, scores) * 10 // max(1, len(ranked)), 10
    )
    route = np.zeros(len(u), dtype=int)
    index = {s: i for i, s in enumerate(u)}
    for j, (_, names) in enumerate(sorted(item["routes"])):
        for rank, s in enumerate(names):
            if s in index and not route[index[s]]:
                route[index[s]] = 1 + 5 * j + rank * 5 // len(names)
    require(np.all(route > 0), "Unmapped route")
    features = np.column_stack([factors[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11]], paths])
    require(
        features.shape == (len(u), 17) and np.all((features >= 0) & (features <= 1)), "Bad features"
    )
    return np.column_stack([decile, route, np.minimum((features * 5).astype(int), 4)])


def history_tables(bins, tickers, hits, ends, day):
    """按已成熟股票日累计组内命中偏差。仅允许使用决策日之前已结束的五日窗口。"""
    import numpy as np

    require(
        len(bins) == len(tickers) == len(hits) == len(ends) > 0 and max(ends) < day,
        "Immature history",
    )
    d = bins[:, 0]

    def shrink(group, value, size, prior):
        return np.bincount(group, weights=value, minlength=size) / (
            np.bincount(group, minlength=size) + prior
        )

    base = shrink(d, hits, 11, 200)
    residual = hits - base[d]
    # 收缩稀疏格，避免少数极端股票或单一路由高估命中概率。
    return (
        base,
        shrink(51 * d + bins[:, 1], residual, 561, 1500),
        shrink(tickers, residual, 20000, 120),
        np.array([shrink(5 * d + x, residual, 55, 1000) for x in bins[:, 2:].T]),
    )


def history_orders(u, bins, tickers, tables, fallback):
    """同一分数档内修正量价、来源、历史个股偏差。热身期原样沿用 F104。"""
    import numpy as np

    if tables is None or len(u) <= 500:
        return {k: list(fallback) for k in HISTORY_BIN_RULES}
    base, route, ticker, effects = tables
    d = bins[:, 0]
    # 用累计命中率校准分数档，档内按输入顺序稳定打破并列。
    b = base[d]
    r = route[51 * d + bins[:, 1]]
    t = ticker[tickers]
    x = effects[np.arange(17)[:, None], 5 * d + bins[:, 2:].T]
    pv = x[[0, 2, 7, 10, 11, 12, 15]].sum(axis=0)
    path = x[[2, 4, 9, 11, 13, 14, 16]].sum(axis=0)
    values = (b + pv, b + r, b + t, b + 0.5 * (pv + path + r + t), pv, b + path)
    return {
        k: [u[i] for i in np.argsort(-v, kind="stable")[:500]]
        for k, v in _rule_pairs(HISTORY_BIN_RULES, values)
    }


STOCK_FUSION_RULES = {
    "F128": "absolute_probability",
    "F129": "day_centered",
    "F130": "incumbent_correction",
    "F131": "equal_rank",
    "F132": "conservative_rank",
    "F133": "median_rank",
}


def stock_fusion_inputs(item, factors, paths, incumbent, previous):
    """只投影冻结日的量价、分数、来源及此前入池轨迹。缺分独立编码。"""
    import numpy as np

    u = item["orders"]["F01"]
    n = len(u)
    require(len(set(u)) == n <= 800 and len(item["routes"]) == 10, "Invalid pool")
    require(len(incumbent) == min(500, n) and set(incumbent) <= set(u), "Invalid incumbent")
    route = np.zeros((n, 10), dtype=np.float32)
    loc = {s: i for i, s in enumerate(u)}
    for j, (_, symbols) in enumerate(sorted(item["routes"])):
        names = list(dict.fromkeys(symbols))
        for rank, s in enumerate(names):
            if s in loc:
                route[loc[s], j] = 1 - rank / len(names)
    require(np.all(route.max(axis=1) > 0), "Missing route evidence")
    v = np.asarray([item["scores"][s] for s in u], dtype=float)
    ranked = np.sort(v[np.isfinite(v)])
    quantile = np.where(np.isfinite(v), np.searchsorted(ranked, v) / max(len(ranked), 1), -1)
    past = np.array([previous.get(s, (0.0, 0.0, 0.0)) for s in u])
    matrix = np.column_stack(
        [
            incumbent_mask(u, incumbent),
            np.nan_to_num(v, nan=-1),
            quantile,
            np.count_nonzero(route, axis=1),
            route,
            factors,
            paths,
            past,
        ]
    )
    require(matrix.shape == (n, 35) and np.isfinite(matrix).all(), "Bad fusion projection")
    return matrix.astype(np.float32)


def incumbent_mask(u, incumbent):
    chosen = set(incumbent)
    return [s in chosen for s in u]


def stock_fusion_orders(u, matrix, raw):
    """恢复 F119 先验，分别比较三类分数、等权秩、保守秩和中位秩。"""
    import numpy as np

    require(raw.shape == (3, len(u)) and np.isfinite(raw).all(), "Invalid predictions")
    scores = raw.copy()
    prior = np.where(matrix[:, 0] > 0, 0.18, 0.14)
    scores[2] += np.log(prior / (1 - prior))
    ranks = np.array([np.searchsorted(np.sort(x), x) / len(u) for x in scores])
    mean = ranks.mean(axis=0)
    values = (*scores, mean, mean + 0.15 * matrix[:, 0], np.median(ranks, axis=0))
    return {
        k: [u[i] for i in np.argsort(-v, kind="stable")[:500]]
        for k, v in _rule_pairs(STOCK_FUSION_RULES, values)
    }
