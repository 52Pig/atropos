"""Offline paired fusion diagnostics over immutable historical candidate pools."""

from __future__ import annotations

import csv
import gzip
import io
import itertools
import json
import statistics
import uuid
from collections import defaultdict
from html import escape
from pathlib import Path

import numpy as np

from recall.combine import round_robin_candidates
from ..rank_output import _day_pool
from recall_fusion.pipeline import (
    ROOT,
    WARMUP,
    checked_days,
    open_batch,
    n08_source,
    hybrid_source,
    HYBRIDS,
    FALLBACKS,
    fallback_source,
    CONFIDENCE,
    confidence_source,
    ALLOCATION,
    allocation_source,
    n08_order,
    digest,
    encode,
    read,
    write,
    require,
    now,
)


BLOCKED = "v2 缺少逐版本首次可见时间和生效链，禁止按 T+5 推断权重可用性。"
METRICS = ("precision", "recall", "f1")
BANDS = ((1, 10), (11, 20), (21, 50), (51, 100))


def ratio(a, b):
    return a / b if b else None


def matched_capacity(sizes):
    """Retrospective volume control. No labels or eligibility enter allocation."""
    target = sum(sent for _, sent in sizes.values())
    require(all(0 <= sent <= n for n, sent in sizes.values()), "Invalid dynamic capacity")
    left, right = 0, max((n for n, _ in sizes.values()), default=0)
    while left < right:
        mid = (left + right + 1) // 2
        if sum(min(mid, n) for n, _ in sizes.values()) <= target:
            left = mid
        else:
            right = mid - 1
    result = {d: min(left, n) for d, (n, _) in sizes.items()}
    remaining = target - sum(result.values())
    for d in sorted(result):
        if remaining and result[d] < sizes[d][0]:
            result[d] += 1
            remaining -= 1
    require(not remaining, "Volume mismatch")
    return result


def dynamic_controls(sizes, periods):
    result = {"all": matched_capacity(sizes)}
    for start, end in periods:
        subset = {d: v for d, v in sizes.items() if start <= int(d[:4]) <= end}
        result[f"{start}–{end}"] = matched_capacity(subset)
    return result


def freeze(path, manifest):
    batch, inputs, policies = open_batch(path, manifest)
    identity = digest(encode([digest(manifest.read_bytes()), digest(Path(__file__).read_bytes())]))
    target = ROOT / "diagnostics" / identity[:16]
    if target.exists():
        m = read(target / "manifest.json")
        require(m["id"] == identity and m["status"] == "complete", "Wrong diagnostics")
        return target
    stage = ROOT / "staging" / uuid.uuid4().hex
    stage.mkdir(parents=True)
    collisions = []
    history = []
    files = {}
    sizes_by_day = {}
    for day, routes, orders in checked_days(path, manifest):
        lists = {n: [r[1] for r in rows] for n, rows in routes.items()}
        # Replay the old rank-pool adapter on the exact same source rows.
        original = {}
        aliases = {}
        for n, records in routes.items():
            lines = ["date,symbol,factor,rank,side"]
            for rank, sid, symbol, _ in records:
                aliases[symbol] = sid
                lines.append(f"{day[:4]}-{day[4:6]}-{day[6:]},{symbol},{n},{rank},long")
            seen = {}
            for rank, sid, symbol, score in records:
                if sid in seen:
                    collisions.append([day, n, sid, *seen[sid], rank, symbol, score])
                else:
                    seen[sid] = (rank, symbol, score)
            original[n] = "\n".join(lines).encode()
        previous = _day_pool(day, "legacy", original, aliases, 500)
        require([r["security_id"] for r in previous] == orders["F00"], f"Legacy order {day}")
        sizes = sum(map(len, lists.values()))
        unique = len(orders["F01"])
        overlap = 1 - unique / sizes if sizes else None
        regime = "unknown"
        if overlap is not None:
            if len(history) >= 60:
                regime = "high" if overlap > statistics.median(history[-60:]) else "low"
            history.append(overlap)
        loo = {
            name: round_robin_candidates(lists, [n for n in lists if n != name], 500)
            for name in lists
        }
        capacity = {str(b or "all"): orders["F01"][:b] for b in inputs["plan"]["budget_grid"]}
        require(capacity["500"] == orders["F00"], "Budget mismatch")
        if "F31" in orders:
            budget = {"high": 400, "low": 600, "unknown": 500}[regime]
            capacity["F10"] = capacity[str(budget)]
            sent = len(capacity["F10"])
            require(capacity["F10"] == round_robin_candidates(lists, lists, sent), "F10 order")
            sizes_by_day[day] = (unique, sent)
        raw = gzip.compress(
            encode(
                {
                    "routes": [[n, lst] for n, lst in lists.items()],
                    "orders": orders,
                    "loo": loo,
                    "capacity": capacity,
                    "regime": regime,
                }
            ),
            compresslevel=1,
            mtime=0,
        )
        (stage / (day + ".json.gz")).write_bytes(raw)
        files[day] = digest(raw)
    write(
        stage / "manifest.json",
        {
            "id": identity,
            "files": files,
            "batch": batch.name,
            "pools": {k: v["pool_id"] for k, v in policies.items()},
            "status": "complete",
            "mode": "unlabelled",
            "alias_collisions": collisions,
            "volume_controls": dynamic_controls(sizes_by_day, inputs["plan"]["periods"])
            if sizes_by_day
            else {},
        },
    )
    target.parent.mkdir(exist_ok=True)
    stage.rename(target)
    return target


def _labels(dataset, days, aliases, end_dates=None):
    meta = read(dataset)
    require(
        meta["dataset_version"] == "v2" and digest(encode(meta["symbol_aliases"])) == aliases,
        "v2 alias mismatch",
    )
    for month, dates in itertools.groupby(days, key=lambda d: d[:6]):
        dates = list(dates)
        key = f"labels/{month}.csv"
        raw = (dataset.parent / key).read_bytes()
        require(digest(raw) == meta["outputs"][key], f"Label checksum {key}")
        groups = defaultdict(dict)
        rows = csv.reader(io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig"))
        header = next(rows)
        cols = [
            header.index(k)
            for k in (
                "signal_date",
                "security_id",
                "symbol",
                "label_status",
                "recall_target",
                "forward_end_date",
            )
        ]
        for row in rows:
            dt, sid, symbol, status, flag, end = (row[i] for i in cols)
            day = dt.replace("-", "")
            if end_dates is not None and day in end_dates and status == "valid":
                require(end.replace("-", "") == end_dates[day], f"Invalid horizon {day}")
            sid = sid or symbol
            require(
                day.startswith(month)
                and (status != "valid" or (flag.lower() in ("true", "false") and end > dt)),
                f"Bad label {day} {sid}",
            )
            value = status, flag.lower() == "true"
            require(groups[day].setdefault(sid, value) == value, "Conflicting labels")
        for day in dates:
            group = groups[day]
            valid = {s for s, v in group.items() if v[0] == "valid"}
            targets = {s for s in valid if group[s][1]}
            reason = (
                ""
                if valid
                else "not_matured"
                if any(v[0] == "not_matured" for v in group.values())
                else "unknown"
                if group
                else "missing"
            )
            yield day, valid, targets, reason


def review_csv(raw, day, valid, targets, counts):
    from recall_fusion.pipeline import HEADER

    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    require(next(rows) == HEADER, "Wrong holdings header")
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow([*HEADER, "recall_target"])
    for row in rows:
        require(len(row) == len(HEADER) and row[0].replace("-", "") == day, "Wrong signal day")
        sid = row[1]
        flag = "" if sid not in valid else "true" if sid in targets else "false"
        counts[flag or "unknown"] += 1
        writer.writerow([*row, flag])
    return stream.getvalue().encode("utf-8-sig")


def export_target_review(path, dataset):
    """Only attach evaluation labels to copies of already frozen holdings."""
    from tempfile import TemporaryDirectory

    cfg = read(path)
    name = {
        "F334": "F334_v1.0.0",
        "F51": "F51_v1.0.0",
        "F51_8route_fallback": "F51_8route_fallback_2000_2015",
    }[cfg["policy"]]
    pool = ROOT / "pools" / name
    manifest = read(pool / "manifest.json")
    require(manifest["policy"] == cfg["policy"], "Wrong review pool")
    if cfg["policy"] == "F334":
        require(digest(encode(manifest["files"])) == cfg["holdings_sha256"], "Wrong F334 release")
    elif name == "F51_v1.0.0":
        require(manifest["manifest_sha256"] == cfg["manifest_sha256"], "Wrong release")
    alias_hash = (
        cfg["aliases_sha256"]
        if cfg["policy"] == "F334"
        else digest(
            encode(
                read(
                    path.parent
                    / read(path.with_name("recall_fusion_round7.json"))["identity_manifest"]
                )
            )
        )
    )
    label_hash = digest(dataset.read_bytes())
    dest = ROOT / "reviews" / name / label_hash[:16]
    dest.parent.mkdir(parents=True, exist_ok=True)
    files = {}
    counts = defaultdict(int)
    days = sorted(n[:-4] for n in manifest["files"])
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        (stage / "daily").mkdir()
        for i, (day, valid, targets, _) in enumerate(_labels(dataset, days, alias_hash), 1):
            filename = day + ".csv"
            raw = (pool / "holdings" / filename).read_bytes()
            require(digest(raw) == manifest["files"][filename], f"Changed holdings {day}")
            data = review_csv(raw, day, valid, targets, counts)
            target = (dest if dest.exists() else stage) / "daily" / filename
            if not dest.exists():
                target.write_bytes(data)
            require(target.read_bytes() == data, f"Changed review {day}")
            files[filename] = digest(data)
            if i % 500 == 0:
                print(i, day, counts, flush=True)
        require(
            files.keys() == manifest["files"].keys() and digest(dataset.read_bytes()) == label_hash,
            "Incomplete review",
        )
        summary = {
            "use": "evaluation_only",
            "dataset": label_hash,
            "pool": digest(encode(manifest)),
            "counts": dict(counts),
            "files": files,
        }
        if dest.exists():
            require(read(dest / "manifest.json") == summary, "Review mismatch")
        else:
            write(stage / "manifest.json", summary)
            stage.rename(dest)
    print(dict(counts), flush=True)
    return dest / "daily"


PROXIES = {
    "S04": "历史精度",
    "S05": "名次段",
    "S06": "独有贡献",
    "S08": "状态自适应",
    "S09": "月末行业上限",
}


def proxy_source(path):
    cfg = read(path)
    base, inputs, _, _ = allocation_source(path.with_name("recall_fusion_allocation.json"))
    folder = ROOT / "diagnostics" / "78171558e44ed53c"
    lock = read(folder / "manifest.json", cfg["parent_sha256"])
    require(
        lock["plan"] == base
        and cfg["source"] == base["source"]
        and cfg["comparison_family"] == list(PROXIES)
        and list(inputs["days"]) == list(lock["files"]),
        "Wrong proxy source",
    )
    return cfg, inputs, folder, lock


def proxy_counts(item, valid, targets):
    union = set(item["orders"]["F01"])
    counts = np.zeros((1 + 6 * len(item["routes"]), 2), dtype=np.int64)

    def record(i, ids):
        counts[i] = len(ids & valid), len(ids & targets)

    record(0, union)
    support = defaultdict(int)
    for _, seq in item["routes"]:
        for s in set(seq):
            support[s] += 1
    for i, (_, seq) in enumerate(item["routes"]):
        base = 1 + i * 6
        record(base, set(seq))
        record(base + 1, {s for s in seq if support[s] == 1})
        for j, (lo, hi) in enumerate(BANDS):
            record(base + 2 + j, set(seq[lo - 1 : hi]) - set(seq[: lo - 1]))
    return counts


def proxy_weights(history, cutoff):
    rows = [r for r in history if r[1] < cutoff][-252:]
    require(all(d < end < cutoff for d, end, _, _ in rows), "Unmatured history")
    result = {"cutoff": cutoff, "days": len(rows), "last_end": rows[-1][1] if rows else None}
    if len(rows) < 126:
        return result
    for regime in ("all", "high", "low"):
        selected = [c for _, _, r, c in rows if regime == "all" or regime == r]
        if len(selected) < 60:
            continue
        counts = np.sum(selected, axis=0)
        if not counts[0, 0]:
            continue
        prior = counts[0, 1] / counts[0, 0]
        weights = []
        for group in counts[1:].reshape(-1, 6, 2):
            parent = (group[0, 1] + 200 * prior) / (group[0, 0] + 200)
            weights.append([parent] + [(h + 200 * parent) / (n + 200) for n, h in group[1:]])
        result[regime] = {"weights": weights, "counts": counts.tolist(), "days": len(selected)}
    return result


def proxy_orders(item, weights, sectors):
    orders = item["orders"]
    union = orders["F01"]
    refs = {s: [] for s in union}
    for i, (_, seq) in enumerate(item["routes"]):
        seen = set()
        for r, s in enumerate(seq, 1):
            if s not in seen:
                refs[s].append((r, i))
                seen.add(s)
    require(all(refs.values()), "Missing route evidence")
    ties = {s: (*min(v), s) for s, v in refs.items()}

    def take(scores):
        return sorted(union, key=lambda s: (-scores[s], ties[s]))

    rrf = take({s: sum(1 / (60 + r) for r, _ in v) for s, v in refs.items()})
    require(rrf[:500] == orders["F02"], "RRF mismatch")
    kept, rest = [], []
    used = defaultdict(int)
    for s in rrf:
        sector = sectors.get(s)
        if sector and used[sector] >= 75:
            rest.append(s)
        else:
            kept.append(s)
            used[sector] += 1
    result = {"S09": (kept + rest)[:500]}
    if "all" not in weights:
        return {**result, **{k: orders["F00"] for k in PROXIES if k != "S09"}}
    w = weights["all"]["weights"]
    state = weights.get(item["regime"], weights["all"])["weights"]
    scores = {k: {} for k in PROXIES if k != "S09"}
    for s, v in refs.items():
        scores["S04"][s] = max(w[i][0] / (60 + r) for r, i in v)
        scores["S05"][s] = max(w[i][2 + (r > 10) + (r > 20) + (r > 50)] for r, i in v)
        scores["S06"][s] = max(w[i][int(len(v) == 1)] / (60 + r) for r, i in v)
        scores["S08"][s] = max(state[i][0] / (60 + r) for r, i in v)
    return {**result, **{k: take(x)[:500] for k, x in scores.items()}}


def freeze_proxy(path, dataset, market):
    """Historical sensitivity only. Score each month before ingesting its outcomes."""
    from collections import deque
    from tempfile import TemporaryDirectory

    cfg, inputs, folder, base = proxy_source(path)
    days = list(base["files"])
    ends = dict(zip(days, days[5:]))
    history = deque(maxlen=270)
    code = digest(Path(__file__).read_bytes())
    files, months = {}, {}
    cutoff = "20151231"
    with TemporaryDirectory(dir=ROOT / "staging", delete=False) as tmp:
        stage = Path(tmp)
        print("staging", stage, flush=True)
        for month, group in itertools.groupby(days, key=lambda d: d[:6]):
            dates = list(group)
            require(cutoff < dates[0], "Wrong cutoff")
            w = proxy_weights(history, cutoff)
            raw = (market / cutoff[:4] / f"hs_quant_base_{cutoff}.json").read_bytes()
            w["snapshot"] = digest(raw)
            sectors = {}
            decoder = json.JSONDecoder()
            for line in io.BytesIO(raw):
                if not line.strip():
                    continue
                prefix = line[:8192].decode("utf8", errors="ignore")
                s, _ = decoder.raw_decode(prefix, 1)
                info, _ = decoder.raw_decode(prefix, prefix.index('"i":') + 4)
                require(s not in sectors, "Duplicate stock")
                require(info["trade_date"] == cutoff, "Wrong industry date")
                name = info.get("industry_name")
                if name and name not in ("未知", "其他", "--"):
                    sectors[s] = name
            del raw
            months[month] = w
            items = {}
            for day in dates:
                blob = (folder / (day + ".json.gz")).read_bytes()
                require(digest(blob) == base["files"][day], "Source changed")
                item = json.loads(gzip.decompress(blob))
                require(item["cutoff"][:10].replace("-", "") == day, "Wrong day")
                extra = proxy_orders(item, w, sectors)
                item["orders"] = {
                    **{k: item["orders"][k] for k in ("F00", "F01", "F02", "F34", "F37", "F51")},
                    **extra,
                }
                item["proxy_warmup"] = "all" not in w
                item["missing_sector"] = sum(s not in sectors for s in item["orders"]["F01"])
                item["weight_hash"] = digest(encode(w))
                items[day] = item
                blob = gzip.compress(encode(item), compresslevel=1, mtime=0)
                files[day] = digest(blob)
                (stage / (day + ".json.gz")).write_bytes(blob)
            cutoff = dates[-1]
            print(month, len(files), flush=True)
            if cutoff != days[-1]:
                for day, v, y, reason in _labels(dataset, dates, inputs["aliases"], ends):
                    require(not reason, "Missing history")
                    history.append(
                        (day, ends[day], items[day]["regime"], proxy_counts(items[day], v, y))
                    )
        ds = digest(dataset.read_bytes())
        uid = digest(encode([cfg, code, ds, files]))
        pools = {
            k: base["pools"][k] if k in base["pools"] else digest(encode([uid, k]))
            for k in item["orders"]
        }
        write(
            stage / "manifest.json",
            {
                **base,
                "mode": "monthly_proxy",
                "months": months,
                "id": uid,
                "files": files,
                "plan": cfg,
                "pools": pools,
                "code": code,
                "dataset": ds,
            },
        )
        dest = ROOT / "diagnostics" / uid[:16]
        require(not dest.exists(), "Already frozen")
        stage.rename(dest)
        print(dest, flush=True)


def counts(s, v, y):
    valid = len(s & v)
    h = len(s & y)
    return {
        "sent": len(s),
        "valid_n": valid,
        "invalid": len(s) - valid,
        "hits": h,
        "precision": ratio(h, valid),
        "recall": ratio(h, len(y)),
        "f1": ratio(2 * h, valid + len(y)),
    }


def difference(x, y):
    return x - y if x is not None and y is not None else None


def compare(u, a, s, v, y):
    require(a <= u and s <= u and y <= v, "Non-comparable pools")
    g = len(u & y)
    data = counts(s, v, y)
    h = data["hits"]
    base = counts(a, v, y)
    plus, minus = s - a, a - s
    gain = len(plus & y)
    loss = len(minus & y)
    keep = ratio(h, g)
    fraction = ratio(len(s), len(u))
    require(
        len(y) == len(y - u) + len((u - s) & y) + h and gain - loss == h - base["hits"],
        "Conservation failure",
    )
    return dict(
        data,
        union_n=len(u),
        target_n=len(y),
        union_hits=g,
        missed_outside=len(y - u),
        cut_hits=g - h,
        cut=len(u - s),
        output_target_share=ratio(h, len(s)),
        retention=keep,
        delta_retention=difference(keep, ratio(base["hits"], g)),
        loss_rate=ratio(g - h, g),
        candidate_retention=fraction,
        compression=ratio(len(u - s), len(u)),
        efficiency=ratio(keep, fraction) if keep is not None else None,
        added=len(plus),
        displaced=len(minus),
        added_valid=len(plus & v),
        lost_valid=len(minus & v),
        added_hits=gain,
        lost_hits=loss,
        added_precision=ratio(gain, len(plus & v)),
        lost_precision=ratio(loss, len(minus & v)),
        net_hits=gain - loss,
        **{"delta_" + k: difference(data[k], base[k]) for k in METRICS},
    )


class Output:
    def __init__(self, folder):
        self.folder = folder
        self.files = {}
        self.writers = {}

    def emit(self, key, **row):
        if key not in self.files:
            f = (self.folder / (key + ".csv")).open("x", encoding="utf-8-sig", newline="")
            self.files[key] = f
            self.writers[key] = csv.DictWriter(f, fieldnames=list(row))
            self.writers[key].writeheader()
        self.writers[key].writerow(row)

    def close(self):
        for f in self.files.values():
            f.close()


def diagnostics(out, day, item, v, y):
    routes = dict(item["routes"])
    sets = {n: set(values) for n, values in routes.items()}
    u = set(item["orders"]["F01"])
    a = set(item["orders"]["F00"])
    support = defaultdict(int)
    for group in sets.values():
        for s in group:
            support[s] += 1

    def emit(key, group, **fields):
        out.emit(
            key,
            date=day,
            **fields,
            **counts(group, v, y),
            kept=len(group & a),
            selection=ratio(len(group & a), len(group)),
            cut_hits=len((group - a) & y),
        )

    for i, j in itertools.combinations(sets, 2):
        x, z = sets[i], sets[j]
        n = len(x & z)
        emit(
            "overlap",
            x & z,
            left=i,
            right=j,
            union=len(x | z),
            jaccard=ratio(n, len(x | z)),
            left_fraction=ratio(n, len(x)),
            right_fraction=ratio(n, len(z)),
        )
    for k in range(1, len(routes) + 1):
        emit("consensus", {s for s in u if support[s] == k}, support=k)
    for policy, order in item["orders"].items():
        selected = set(order)
        total = 0.0
        for name, group in sets.items():
            lost = (group - selected) & y
            share = sum(1 / support[s] for s in lost)
            total += share
            unique = {s for s in group if support[s] == 1}
            out.emit(
                "policy_routes",
                date=day,
                policy=policy,
                route=name,
                size=len(group),
                kept=len(group & selected),
                selection=ratio(len(group & selected), len(group)),
                lost_hits=len(lost),
                allocated_hits=share,
                unique=len(unique),
                unique_kept=len(unique & selected),
                unique_lost_hits=len(lost & unique),
            )
        require(abs(total - len((u - selected) & y)) < 1e-7, "Policy attribution mismatch")
    allocated = 0.0
    for name, lst in routes.items():
        single = {s for s in lst if support[s] == 1}
        emit("unique", single, route=name, contribution=ratio(len(single & y), len(u & y)))
        other = set(item["loo"][name])
        rest = set().union(*(g for n, g in sets.items() if n != name))
        emit(
            "leave_one_out",
            other,
            removed=name,
            underfilled=len(other) < 500,
            union_delta=len((u - rest) & y),
            sent_delta=len(a) - len(other),
            hits_delta=len(a & y) - len(other & y),
            precision_delta=difference(
                ratio(len(a & y), len(a & v)), ratio(len(other & y), len(other & v))
            ),
        )
        for lo, hi in BANDS:
            band = set(lst[lo - 1 : hi]) - set(lst[: lo - 1])
            for mode, subset in (("band", band), ("top", set(lst[:hi]))):
                emit(
                    "rank_bands",
                    subset,
                    route=name,
                    mode=mode,
                    lower=lo if mode == "band" else 1,
                    upper=hi,
                )
            for k in range(1, len(routes) + 1):
                cut = {s for s in band - a if support[s] == k}
                attributed = len(cut & y) / k
                allocated += attributed
                emit(
                    "cuts",
                    cut,
                    route=name,
                    lower=lo,
                    upper=hi,
                    support=k,
                    allocated_hits=attributed,
                    allocated_count=len(cut) / k,
                )
    require(abs(allocated - len((u - a) & y)) < 1e-7, "Attribution mismatch")
    prev = set()
    for budget in ("300", "400", "500", "600", "all"):
        group = set(item["capacity"][budget])
        added = group - prev
        emit(
            "capacity",
            group,
            budget=budget,
            truncated=len(group) < len(u),
            extra_valid=len(added & v),
            extra_hits=len(added & y),
            marginal_precision=ratio(len(added & y), len(added & v)),
        )
        prev = group


def avg(values):
    good = [x for x in values if x is not None]
    return statistics.fmean(good) if good else None


def summarize(rows):
    if not rows:
        return {"days": 0}
    fields = [k for k, v in rows[0].items() if isinstance(v, (float, int)) or v is None]
    result = {k: avg([r[k] for r in rows]) for k in fields}
    totals = {
        k: sum(r[k] for r in rows)
        for k in ("hits", "union_hits", "valid_n", "sent", "target_n", "net_hits")
    }
    result.update(
        days=len(rows),
        totals=totals,
        valid_days={k: sum(r[k] is not None for r in rows) for k in fields},
        total_output_target_share=ratio(totals["hits"], totals["sent"]),
        total_retention=ratio(totals["hits"], totals["union_hits"]),
        total_precision=ratio(totals["hits"], totals["valid_n"]),
        total_recall=ratio(totals["hits"], totals["target_n"]),
    )
    return result


def inference(rows, params):
    n = len(rows)
    block = params["block"]
    if n < block:
        return {}
    rng = np.random.Generator(np.random.PCG64(params["seed"]))
    starts = rng.integers(0, n - block + 1, size=(params["repeats"], (n + block - 1) // block))
    idx = (starts[:, :, None] + np.arange(block)).reshape(len(starts), -1)[:, :n]
    result = {}
    for key in (
        "net_hits",
        "delta_precision",
        "delta_recall",
        "delta_f1",
        "retention",
        "delta_retention",
        "vs_f14",
        "vs_f19",
        "vs_f24",
        "vs_f30",
        "vs_f34",
        "vs_f37",
        "vs_f42",
        "vs_f51",
    ):
        if key not in rows[0]:
            continue
        values = np.array([r[key] for r in rows], dtype=float)
        if not np.isfinite(values).all():
            continue
        draws = values[idx].mean(axis=1)
        result[key] = np.quantile(draws, [0.025, 0.975]).tolist()
        if key == "net_hits":
            result["p"] = (1 + int(np.sum(draws - values.mean() >= values.mean()))) / (
                len(draws) + 1
            )
    return result


def holm(values):
    out = {}
    last = 0
    for i, key in enumerate(sorted(values, key=values.get)):
        last = max(last, min(1.0, values[key] * (len(values) - i)))
        out[key] = last
    return out


def by_period(rows, plan, out):
    result = {}
    for start, end in plan["periods"]:
        period = f"{start}–{end}"
        methods = {}
        pvals = dict.fromkeys(plan["comparison_family"], 1.0)
        for k, all_rows in rows.items():
            group = [r for r in all_rows if start <= int(r["date"][:4]) <= end]
            if not group:
                continue
            summary = summarize(group)
            joint = [r for r in group if r["sent"] == 500 and r["full"]]
            summary["joint"] = {**summarize(joint), "ci": inference(joint, plan["bootstrap"])}
            summary["years"] = {
                str(y): summarize([r for r in group if int(r["date"][:4]) == y])
                for y in range(start, end + 1)
            }
            summary["regimes"] = {
                s: summarize([r for r in group if r["regime"] == s])
                for s in ("unknown", "high", "low")
            }
            summary["worst_year"] = min(
                (r["net_hits"], y) for y, r in summary["years"].items() if r["days"]
            )
            if k in WARMUP or k in PROXIES:
                live = [r for r in group if not r["warmup"]]
                summary["after_warmup"] = summarize(live)
                summary["after_warmup"]["ci"] = inference(live, plan["bootstrap"])
            vals = []
            for j, r in enumerate(group):
                rolling = None
                if j >= 251:
                    rolling = avg([item["net_hits"] for item in group[j - 251 : j + 1]])
                    vals.append((rolling, r["date"]))
                out.emit(
                    "stability",
                    date=r["date"],
                    year=r["date"][:4],
                    policy=k,
                    regime=r["regime"],
                    net_hits=r["net_hits"],
                    rolling252=rolling,
                )
            summary["worst252"] = min(vals) if vals else None
            summary["positive252"] = ratio(sum(v > 0 for v, _ in vals), len(vals))
            ci = inference(group, plan["bootstrap"])
            summary["ci"] = ci
            summary["same_set_days"] = sum(r["added"] == 0 and r["displaced"] == 0 for r in group)
            if k in pvals:
                pvals[k] = ci.get("p", 1.0)
                summary["gaps"] = [
                    [
                        difference(summary[f], threshold)
                        for f, threshold in zip(("total_retention", "precision", "net_hits"), level)
                    ]
                    for level in plan["acceptance"]
                ]
            methods[k] = summary
        if methods:
            result[period] = {"methods": methods, "p": pvals, "holm": holm(pvals)}
    return result


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.4f}"
    return escape(str(x))


def pct(x):
    return "—" if x is None else f"{100 * x:.3f}%"


def table(headers, rows):
    return (
        "<table><thead><tr>"
        + "".join(f"<th>{h}</th>" for h in headers.split())
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{fmt(x)}</td>" for x in row) + "</tr>" for row in rows)
        + "</tbody></table>"
    )


def html(summary):
    parts = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><title>九路召回融合 · 历史回放</title>
<style>body{margin:3% auto;width:94%;font:15px/1.65 system-ui;color:#18364a;background:#f4f7fa}h2{border-top:3px solid #12817b;padding-top:20px}table{background:white;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin:14px 0}td,th{text-align:right;padding:8px;border-bottom:1px solid #dae4ea}th{color:white;background:#16364b}td:first-child,th:first-child{text-align:left}strong{color:#006b60}details{margin:12px 0}summary{cursor:pointer;font-weight:600}</style>
<h1>九路召回融合 · 历史回放</h1>
<p>F00 发布顺序轮询 · F01 全并集 · F02 倒数名次融合（K=60） · F03 支持路数。固定预算 500，以相同输入和成熟日期下输出的累计目标命中数最大化为目标。输出目标股留存比例 = 输出命中目标股总数 ÷ 实际输出股票总数。输入目标股留存比例 = 输出命中目标股总数 ÷ 输入命中目标股总数。上限仅适用于标准融合方案，容量对照按实际数量计算。区间为 20 日移动区块配对重采样 2,000 次的 95% 区间。</p>"""
    ]
    parts.append(
        f"<p>冻结 {summary['requested']} 日，成熟 {summary['mature']} 日。排除 {escape(str(summary['excluded']))}。同路别名重复 {summary['alias_collisions']} 股次，仅首名计票，保留原名次。历史研究，禁止自动发布。旧报告逐日对账 {escape(str(summary['legacy']))}。</p>"
    )
    second = "F07" in summary["comparison_family"]
    third = "F15" in summary["comparison_family"]
    fourth = "F21" in summary["comparison_family"]
    fifth = "F23" in summary["comparison_family"]
    sixth = "F27" in summary["comparison_family"]
    seventh = "F31" in summary["comparison_family"]
    reuse = "F37" in summary["comparison_family"]
    proxy = "S04" in summary["comparison_family"]
    if proxy:
        parts[0] = parts[0].replace("F03 支持路数", "S04/S05/S06/S08 历史权重 · S09 上月末行业")
        parts.append(
            "<p>仅作敏感性分析。缺少真实历史版本，五项对 F00 分期 Holm 校正，不用于上线。每月先冻结名单，历史权重仅使用观察结束日早于上月末的样本。</p>"
        )
    allocation = "F62" in summary["comparison_family"]
    if allocation:
        parts[0] = parts[0].replace(
            "F03 支持路数", "F62/F66 动态配额 · F63/F67 来源去冗余 · F65/F68 边界保护"
        )
        parts.append(
            "<p>固定 500 只，模拟日终 23:59:59。通路配额变化不增加总量，同量、等总量对照均为 F00。只复用冻结分数，无训练。六项按期对 F00 做 Holm 校正。对 F51 的区间仅辅助。两期均参与研究，供应商首次可用及修订链未证实。</p>"
        )
    confidence = "F54" in summary["comparison_family"]
    if confidence:
        parts[0] = parts[0].replace("F03 支持路数", "F54–F58 原始概率与共识")
        parts.append(
            "<p>日终模拟 23:59:59，固定 F51 缺分位置。F56 主版本，五项对 F00 分期 Holm 校正。对 F51 的区间仅为辅助比较。两期均参与研究，缺少供应商首次可用及修订证据。</p>"
        )
    fallback = "F46" in summary["comparison_family"]
    if fallback:
        parts[0] = parts[0].replace(
            "F03 支持路数", "F34 持续性 · F37 模型 · F42 缺分混排 · F46–F53 补位实验"
        )
        parts.append(
            "<p>模拟日终 23:59:59，原九路名单 18:00 冻结，不重训。八项分别对 F00 做分期 Holm 校正。F42 为辅助对照，F48 是等量固定种子随机补位。未纳入随机种子变化的不确定性。</p>"
        )
    hybrid = "F38" in summary["comparison_family"]
    if hybrid:
        parts[0] = parts[0].replace("F03 支持路数", "F34 持续性 · F37 复用 N-08 · F38–F45 组合")
        parts.append(
            "<p>日终 23:59:59 研究回放。沿用 F37 全并集分数，无重训。每期八项对 F00 做 Holm 校正，对 F34、F37 为辅助比较。</p>"
        )
    if reuse:
        parts[0] = parts[0].replace(
            "F03 支持路数", "F34 支持数与历史频率 · F37 复用 N-08 LightGBM 1.1.0"
        )
        parts.append(
            f"<p>F37 按年度 Engine 给九路全并集打分，分数降序，平分沿用轮询。全部冻结日缺分 {summary['missing'][0]:,} 股次，尾部补入 {summary['missing'][1]:,} 股次。模拟截止改为当日 23:59:59，原 18:00 名单不变。未重新训练，未使用融合专属特征。主检验仅 F37 对 F00，F34 为辅助对照。</p>"
        )
    if seventh:
        parts[0] = parts[0].replace(
            "F03 支持路数",
            "F30 等分融合 · F31 支持数开方 · F32 仅历史频率 · F33 长窗 · F34 等权中窗 · F35 单路同分处理 · F36 指数衰减",
        )
        parts.append(
            "<p>第七轮六项主检验按期对 F00 做 Holm 校正。对 F30 为描述性配对比较。F33 前 60 日、F30 和其余新方法前 20 日回退 F02。F10 单列。</p>"
        )
    if sixth:
        parts[0] = parts[0].replace(
            "F03 支持路数",
            "F24 原始分数分位 · F27 全距缩放 · F28 通路持续性权重 · F29 边际覆盖权重 · F30 等分对照",
        )
        parts.append(
            "<p>第六轮四项主检验均对 F00，另列相对 F24 的描述性配对差值。F24 和 F27–F30 前 20 日回退 F02，均保留在主表。历史频率截止上一交易日。F30 仅在破同分时使用原始名次。</p>"
        )
    if fifth:
        parts[0] = parts[0].replace(
            "F03 支持路数",
            "F14 跨日持续性 · F19 跨周期持续性 · F23 通路内持续性 · F24 原始分数分位 · F25 通路组合共识 · F26 信号生命周期",
        )
        parts.append(
            "<p>第五轮四项主检验均对 F00，另列相对 F19 的配对差值，仅供描述。F14 前 5 日、F19 和 F23–F26 前 20 日回退 F02，均保留在主表。历史窗口截止上一交易日。</p>"
        )
    if fourth:
        parts[0] = parts[0].replace(
            "F03 支持路数",
            "F14 跨日持续性 · F19 跨周期持续性 · F20 新老平衡 · F21 边界替换 · F22 多维评分",
        )
        parts.append(
            "<p>第四轮四项主检验均对 F00，与 F14 的配对差值仅供描述。F19 前 20 个交易日、F14 和 F20–F22 前 5 日回退 F02。F21 预热后保护轮询前 400，只重排第 401–600 名。</p>"
        )
    if third:
        parts[0] = parts[0].replace(
            "F03 支持路数",
            "F14 跨日持续性 · F15 时间衰减 · F16 连续召回 · F17 名次改善 · F18 支持增强",
        )
        parts.append(
            "<p>第三轮四项主检验均对 F00。与 F14 的配对差值为辅助描述。前五个交易日 F14–F18 回退 F02，保留在主表。各方法只使用截至信号日的名单。</p>"
        )
    if second:
        parts[0] = parts[0].replace(
            "F03 支持路数",
            "第二轮 · F07 相关性降权 · F12 最佳相对名次 · F13 头部倒数名次 · F14 跨日持续性",
        )
        parts.append(
            "<p>四项主检验均对 F00。F02 仅作辅助对照。F07、F14 的前 60、5 个交易日分别回退到 F02，保留在主表中。正负差值按待测减基线计算。</p>"
        )
    parts.append(
        f"<p>方案版本 {escape(summary['version'])} · Holm 族 {escape(', '.join(summary['comparison_family']))} · 路由版本 {escape(str(summary['routes']))}</p>"
    )
    for period, data in summary["periods"].items():
        methods = data["methods"]
        parts.append(f"<h2>{period} · {methods['F00']['days']} 个成熟日</h2>")
        parts.append(
            table(
                "方法 累计输出命中 日均输出命中 日均发送 日均有效 输出目标股留存比例（最多500只） 输入目标股留存比例（最多800只） Precision Recall F1 并集外漏选 截断命中损失",
                [
                    [
                        k,
                        v["totals"]["hits"],
                        v["hits"],
                        v["sent"],
                        v["valid_n"],
                        pct(ratio(v["totals"]["hits"], v["totals"]["sent"])),
                        *[pct(v[f]) for f in ("total_retention", "precision", "recall", "f1")],
                        v["missed_outside"],
                        v["cut_hits"],
                    ]
                    for k, v in methods.items()
                ],
            )
        )
        parts.append("<h3>等预算替换与稳定性</h3>")

        def interval(v):
            return " / ".join(fmt(x) for x in v["ci"].get("net_hits", []))

        parts.append(
            table(
                "方法 同集合天数 新增数 新增命中 挤出命中 日净增 95%区间 p Holm 最差年 年净增日均 最差252日 正窗口占比",
                [
                    [
                        k,
                        v["same_set_days"],
                        v["added"],
                        v["added_hits"],
                        v["lost_hits"],
                        v["net_hits"],
                        interval(v),
                        data["p"][k],
                        data["holm"][k],
                        v["worst_year"][1],
                        v["worst_year"][0],
                        v["worst252"][0] if v["worst252"] else None,
                        pct(v["positive252"]),
                    ]
                    for k, v in methods.items()
                    if k in data["p"]
                ],
            )
        )
        if confidence or allocation or proxy:
            family_names = PROXIES if proxy else ALLOCATION if allocation else CONFIDENCE
            parts.append(
                "<h3>融合实验 · 相对 F51 的配对差值</h3>"
                + table(
                    "方案 日均换入 日净增 95%区间 对F37净增",
                    [
                        [
                            k + " " + family_names[k],
                            v["added_vs_f51"],
                            v["vs_f51"],
                            " / ".join(fmt(x) for x in v["ci"]["vs_f51"]),
                            v["vs_f37"],
                        ]
                        for k, v in sorted(methods.items(), key=lambda x: -x[1]["hits"])
                        if k in family_names
                    ],
                )
            )
        if fallback:
            parts.append(
                "<h3>补位实验 · 相对 F42 的配对差值</h3>"
                + table(
                    "方案 日均换入 日净增 95%区间 对F37净增",
                    [
                        [
                            k + " " + FALLBACKS[k],
                            v["added_vs_f42"],
                            v["vs_f42"],
                            " / ".join(fmt(x) for x in v["ci"]["vs_f42"]),
                            v["vs_f37"],
                        ]
                        for k, v in sorted(methods.items(), key=lambda x: -x[1]["hits"])
                        if k in FALLBACKS
                    ],
                )
            )
        if hybrid:
            parts.append(
                "<h3>双榜组合 · 日均净增及配对 95% 区间</h3>"
                + table(
                    "方案 对F34 区间 对F37 区间 对F37换入",
                    [
                        [
                            k + " " + HYBRIDS[k],
                            v["vs_f34"],
                            " / ".join(fmt(x) for x in v["ci"]["vs_f34"]),
                            v["vs_f37"],
                            " / ".join(fmt(x) for x in v["ci"]["vs_f37"]),
                            v["added_vs_f37"],
                        ]
                        for k, v in sorted(methods.items(), key=lambda kv: -kv[1]["hits"])
                        if k in HYBRIDS
                    ],
                )
            )
        if reuse:
            v = methods["F37"]
            parts.append(
                f"<p>相对 F34 日均换入 {v['added_vs_f34']:.2f} 只，净增命中 {v['vs_f34']:+.3f} 只，配对 95% 区间 [{v['ci']['vs_f34'][0]:.3f}, {v['ci']['vs_f34'][1]:.3f}]。</p>"
            )
        if third or fourth or fifth or sixth or seventh:
            reference = "F30" if seventh else "F24" if sixth else "F19" if fifth else "F14"
            key = "vs_" + reference.lower()
            parts.append(
                f"<h3>相对 {reference} 的变化（辅助对照）</h3>"
                + table(
                    "方法 日均换入 日均净增命中 配对95%区间 非预热天数 非预热对F00日净增",
                    [
                        [
                            k,
                            v["added_" + key],
                            v[key],
                            " / ".join(fmt(x) for x in v["ci"].get(key, [])) or "—",
                            v["after_warmup"]["days"],
                            v["after_warmup"].get("net_hits"),
                        ]
                        for k, v in methods.items()
                        if k in data["p"]
                    ],
                )
            )
        if second:
            parts.append(
                table(
                    "方法 对F02日净增 非预热天数 非预热对F00日净增",
                    [
                        [
                            k,
                            v["vs_rrf"],
                            v.get("after_warmup", v)["days"],
                            v.get("after_warmup", v).get("net_hits"),
                        ]
                        for k, v in methods.items()
                        if k in data["p"]
                    ],
                )
            )
        for k, v in methods.items():
            if "gaps" not in v:
                continue
            passed = (
                all(x is not None and x >= 0 for x in v["gaps"][0])
                and v["ci"].get("net_hits", [0])[0] > 0
            )
            parts.append(
                f"<p><strong>{k} {'达到阶段门槛' if passed else '未达阶段门槛'}</strong>　与 85% / 18.5% / +5 的差值及与优秀档 90% / 19.5% / +10 的差值（输入目标股留存比例、精度、净增命中） "
                + "；".join(" / ".join([pct(a), pct(b), fmt(c)]) for a, b, c in v["gaps"])
                + "</p>"
            )
        parts.append(
            table(
                "容量 额外有效 额外命中 边际精度",
                [[k, *v[:2], pct(v[2])] for k, v in summary["capacity"][period].items()],
            )
        )
        parts.append(
            "<details><summary>逐年结果和共同满额日</summary>"
            + table(
                "方法 分组 天数 Precision Recall F1 日净增",
                [
                    [k, y, r["days"], *[pct(r.get(f)) for f in METRICS], r.get("net_hits")]
                    for k, v in methods.items()
                    for y, r in [*v["years"].items(), ("共同满额", v["joint"])]
                ],
            )
            + "</details>"
        )
        parts.append(
            "<details><summary>压缩与替换明细</summary>"
            + table(
                "方法 无效 压缩率 压缩效率 新增精度 挤出精度 ΔPrecision ΔRecall ΔF1",
                [
                    [
                        k,
                        v["invalid"],
                        pct(v["compression"]),
                        v["efficiency"],
                        *[
                            pct(v[f])
                            for f in (
                                "added_precision",
                                "lost_precision",
                                "delta_precision",
                                "delta_recall",
                                "delta_f1",
                            )
                        ],
                    ]
                    for k, v in methods.items()
                ],
            )
            + "</details>"
        )
        parts.append(
            "<details><summary>规模、保留与替换分母（日均）</summary>"
            + table(
                "方法 并集 目标 并集命中 截断数 目标损失率 候选保留率 Δ输入目标股留存比例 新增有效 挤出数 挤出有效",
                [
                    [
                        k,
                        v["union_n"],
                        v["target_n"],
                        v["union_hits"],
                        v["cut"],
                        pct(v["loss_rate"]),
                        pct(v["candidate_retention"]),
                        pct(v["delta_retention"]),
                        v["added_valid"],
                        v["displaced"],
                        v["lost_valid"],
                    ]
                    for k, v in methods.items()
                ],
            )
            + "</details>"
        )
    if seventh:
        parts.append(
            "<h2>F10 动态容量实验</h2><p>使用 F00 顺序。重合度高发 400，低发 600，历史不足发 500。总发送及超额天数含未成熟日，日均指标仅计成熟日。等总量对照按完整冻结日历事后均分，仅用于诊断。日净增为 F10 减该行，容量变化不计为算法收益。超过 500 无法直接交接。<a href='dynamic.csv'>逐日明细</a></p>"
        )
        names = {
            "F10": "动态",
            "same_day": "同日同量轮询",
            "matched": "等总量轮询",
            "fixed500": "固定500",
        }
        parts.append(
            table(
                "区间 方案 总发送 超500天数 成熟日 日均发送 日均命中 Precision Recall F1 F10日净增 95%区间",
                [
                    [
                        period,
                        names[k],
                        v["total"],
                        v["over_budget"],
                        v["days"],
                        v["control_sent"],
                        v["hits"],
                        *[pct(v[f]) for f in METRICS],
                        v["net_hits"],
                        " / ".join(fmt(x) for x in v["ci"].get("net_hits", [])),
                    ]
                    for period, group in summary["dynamic"].items()
                    for k, v in group.items()
                ],
            )
        )
    boundary = (
        "F04、F05 属于首轮，本轮不检验。"
        if proxy
        or allocation
        or confidence
        or fallback
        or hybrid
        or reuse
        or second
        or third
        or fourth
        or fifth
        or sixth
        or seventh
        else "F04、F05 阻塞，按 p=1 保留在四项检验族。"
    )
    parts.append(
        f"<h2>验证边界</h2>{boundary}{BLOCKED}历史别名和模拟截止未通过生产 PIT 认证。全并集超出现有排序容量，未验证同模型 Top20、延迟、内存及独立前向期。保留原轮询。<p>报告模板 1.1.1 · 详见 <a href='summary.json'>汇总</a>、<a href='daily.csv'>逐日明细</a>、<a href='manifest.json'>清单</a>。</p>"
    )
    parts.append(
        "<h3>逐日诊断下载</h3>"
        + " · ".join(
            f"<a href='{k}.csv'>{v}</a>"
            for k, v in zip(
                "overlap consensus rank_bands unique cuts leave_one_out stability capacity alias_collisions policy_routes".split(),
                "重合 共识 名次 独有 截断 逐路剔除 稳定性 容量 别名冲突 各方案逐路损失分摊".split(),
            )
        )
    )
    return "".join(parts)


def evaluate_dynamic(output, store, controls, day, item, v, y, reason):
    order = item["orders"]["F01"]
    sent = item["capacity"]["F10"]
    require(sent == order[: len(sent)], "F10 daily control mismatch")
    for period, allocation in controls.items():
        if day not in allocation:
            continue
        pools = {
            "F10": sent,
            "same_day": order[: len(sent)],
            "fixed500": order[:500],
            "matched": order[: allocation[day]],
        }
        for name, lst in pools.items():
            metrics = compare(set(order), set(lst), set(sent), v, y)
            control = counts(set(lst), v, y)
            row = {
                "date": day,
                "period": period,
                "regime": item["regime"],
                "control": name,
                "eligible": not reason,
                "reason": reason,
                "dynamic_sent": len(sent),
                "control_sent": len(lst),
                **{k: None if reason else val for k, val in control.items() if k != "sent"},
                **{
                    k: None if reason else metrics[k]
                    for k in (
                        "net_hits",
                        "delta_precision",
                        "delta_recall",
                        "delta_f1",
                        "added_hits",
                        "lost_hits",
                    )
                },
            }
            output.emit("dynamic", **row)
            store[period][name].append(row)


def dynamic_summary(store, params):
    result = {}
    for period, controls in store.items():
        result[period] = {}
        for name, rows in controls.items():
            valid = [r for r in rows if r["eligible"]]
            total = sum(r["control_sent"] for r in rows)
            if name != "fixed500":
                require(total == sum(r["dynamic_sent"] for r in rows), "F10 total mismatch")
            result[period][name] = dict(
                total=total,
                days=len(valid),
                over_budget=sum(r["control_sent"] > 500 for r in rows),
                ci=inference(valid, params),
                **{
                    k: avg(r[k] for r in valid)
                    for k in (
                        "control_sent",
                        "hits",
                        "precision",
                        "recall",
                        "f1",
                        "net_hits",
                        "delta_precision",
                        "delta_recall",
                        "delta_f1",
                    )
                },
            )
    return result


def evaluate(path, manifest, dataset):
    policy = read(path).get("policy")
    if policy in ("F37", "hybrid", "fallback", "confidence", "allocation", "proxy"):
        cfg, inputs, _, _ = {
            "hybrid": hybrid_source,
            "fallback": fallback_source,
            "confidence": confidence_source,
            "allocation": allocation_source,
            "proxy": proxy_source,
            "F37": n08_source,
        }[policy](path)
        frozen = manifest.parent
        lock = read(manifest)
        require(
            manifest.name == "manifest.json"
            and frozen.resolve() == (ROOT / "diagnostics" / lock["id"][:16]).resolve()
            and lock["plan"] == cfg
            and lock["status"] == "complete"
            and (
                lock["mode"] == "monthly_proxy" and lock["dataset"] == digest(dataset.read_bytes())
                if policy == "proxy"
                else lock["mode"] == "unlabelled"
            ),
            "Wrong F37 freeze",
        )
        batch = ROOT / "pools" / cfg["source"]
        policies = {k: {"pool_id": v} for k, v in lock["pools"].items()}
        plan = {
            **inputs["plan"],
            "policies": list(policies),
            "policy_version": "F37 1.0.0"
            if policy == "F37"
            else "F38–F45 1.0.0"
            if policy == "hybrid"
            else "F46–F53 1.0.0"
            if policy == "fallback"
            else "F54–F58 1.0.0"
            if policy == "confidence"
            else "S04/05/06/08/09 historical proxy"
            if policy == "proxy"
            else "F62/63/65–68 1.0.0",
            "comparison_family": cfg["comparison_family"],
            "rules": {policy: cfg},
            "capacity_policy": None,
        }
    else:
        batch, inputs, policies = open_batch(path, manifest)
        plan = inputs["plan"]
        print("Verifying pools and freezing diagnostics", flush=True)
        frozen = freeze(path, manifest)
    lock = read(frozen / "manifest.json")
    require(list(lock["files"]) == list(inputs["days"]), "Missing diagnostics days")
    label_hash = digest(dataset.read_bytes())
    run_id = digest(encode([lock["id"], label_hash, digest(encode(lock))]))
    target = ROOT / "evaluations" / run_id[:16]
    require(not target.exists(), f"Already evaluated {target}")
    stage = ROOT / "staging" / uuid.uuid4().hex
    stage.mkdir(parents=True)
    output = Output(stage)
    with (stage / "alias_collisions.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "date route id first_rank first_symbol first_score duplicate_rank duplicate_symbol duplicate_score".split()
        )
        writer.writerows(lock["alias_collisions"])
    legacy = (
        ROOT.parent
        / "recall_pipeline/n08_n14_history_v1/n08_lightgbm/evaluations/recall_report.csv"
    )
    old = {}
    if legacy.exists():
        with legacy.open(encoding="utf-8-sig") as f:
            old = {
                r["date"].replace("-", ""): r
                for r in csv.DictReader(f)
                if r["combination"] == "baseline_plus_n08_lightgbm"
            }
    matches = 0
    differences = []
    rows = defaultdict(list)
    dynamic = defaultdict(lambda: defaultdict(list))
    excluded = {}
    print("Reading matured labels", now(), flush=True)
    try:
        for index, (day, v, y, reason) in enumerate(
            _labels(dataset, inputs["days"], inputs["aliases"]), 1
        ):
            raw = (frozen / (day + ".json.gz")).read_bytes()
            require(digest(raw) == lock["files"][day], "Diagnostics changed")
            item = json.loads(gzip.decompress(raw))
            orders = item["orders"]
            u = set(orders["F01"])
            a = set(orders["F00"])
            if "F31" in orders:
                evaluate_dynamic(output, dynamic, lock["volume_controls"], day, item, v, y, reason)
            if reason:
                excluded[day] = reason
            else:
                diagnostics(output, day, item, v, y)
            for k, lst in orders.items():
                s = set(lst)
                require(
                    len(lst) == len(s)
                    and (s == u if k == "F01" else len(s) == len(a) == min(500, len(u))),
                    "Budget mismatch",
                )
                metrics = compare(u, a, s, v, y)
                metrics["vs_rrf"] = len(s & y) - len(set(orders["F02"]) & y)
                if "F37" in orders:
                    reference = set(orders["F34"])
                    metrics["vs_f34"] = len(s & y) - len(reference & y)
                    metrics["added_vs_f34"] = len(s - reference)
                    if policy in ("confidence", "allocation", "proxy"):
                        metrics["vs_f51"] = len(s & y) - len(set(orders["F51"]) & y)
                        metrics["added_vs_f51"] = len(s - set(orders["F51"]))
                    if policy == "fallback":
                        metrics["vs_f42"] = len(s & y) - len(set(orders["F42"]) & y)
                        metrics["added_vs_f42"] = len(s - set(orders["F42"]))
                    if policy in ("hybrid", "fallback", "confidence", "allocation", "proxy"):
                        metrics["vs_f37"] = len(s & y) - len(set(orders["F37"]) & y)
                        metrics["added_vs_f37"] = len(s - set(orders["F37"]))
                    if k == "F37":
                        scores = {sid: v for sid, v in item["scores"].items() if v is not None}
                        require(
                            set(item["scores"]) == u
                            and lst == n08_order(orders["F01"], scores)[:500],
                            "F37 order mismatch",
                        )
                if "F14" in orders:
                    anchor = set(orders["F14"])
                    metrics["vs_f14"] = len(s & y) - len(anchor & y)
                    metrics["added_vs_f14"] = len(s - anchor)
                if "F31" in orders:
                    reference = set(orders["F30"])
                    metrics["vs_f30"] = len(s & y) - len(reference & y)
                    metrics["added_vs_f30"] = len(s - reference)
                if "F27" in orders:
                    reference = set(orders["F24"])
                    metrics["vs_f24"] = len(s & y) - len(reference & y)
                    metrics["added_vs_f24"] = len(s - reference)
                if "F23" in orders:
                    reference = set(orders["F19"])
                    metrics["vs_f19"] = len(s & y) - len(reference & y)
                    metrics["added_vs_f19"] = len(s - reference)
                if reason:
                    metrics = {
                        field: value
                        if field
                        in (
                            "union_n",
                            "sent",
                            "cut",
                            "added",
                            "displaced",
                            "compression",
                            "candidate_retention",
                        )
                        else None
                        for field, value in metrics.items()
                    }
                row = dict(
                    date=day,
                    policy=k,
                    baseline_id=policies["F00"]["pool_id"],
                    candidate_id=policies[k]["pool_id"],
                    eligible=not reason,
                    reason=reason,
                    regime=item["regime"],
                    warmup=item["proxy_warmup"]
                    if k in PROXIES and k != "S09"
                    else index <= WARMUP.get(k, 0),
                    full=len(a) == 500,
                    raw_rows=sum(len(r[1]) for r in item["routes"]),
                    **metrics,
                )
                output.emit("daily", **row)
                if not reason:
                    rows[k].append(row)
                    if k == "F00" and day in old:
                        if all(
                            int(old[day][x]) == row[z]
                            for x, z in (
                                ("sent", "sent"),
                                ("targets", "target_n"),
                                ("hits", "hits"),
                                ("candidates", "valid_n"),
                                ("truncated", "cut"),
                            )
                        ):
                            matches += 1
                        else:
                            differences.append(day)
            if index % 100 == 0:
                print(now(), index, day, flush=True)
        require(
            rows and digest(dataset.read_bytes()) == label_hash, "No labels or changed manifest"
        )
        periods = by_period(rows, plan, output)
    finally:
        output.close()
    cap = defaultdict(lambda: defaultdict(list))
    with (stage / "capacity.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            for period in periods:
                if period[:4] <= row["date"][:4] <= period[-4:]:
                    cap[period][row["budget"]].append(
                        [
                            int(row["extra_valid"]),
                            int(row["extra_hits"]),
                            float(row["marginal_precision"]) if row["marginal_precision"] else None,
                        ]
                    )
    capacity = {
        period: {b: [avg(col) for col in zip(*values)] for b, values in groups.items()}
        for period, groups in cap.items()
    }
    summary = {
        "periods": periods,
        "version": plan["policy_version"],
        "routes": {n: r["version"] for n, r in inputs["routes"].items()},
        "comparison_family": plan["comparison_family"],
        "capacity": capacity,
        "dynamic": dynamic_summary(dynamic, plan["bootstrap"]),
        "legacy": {"matched": matches, "different": differences, "available": len(old)},
        "alias_collisions": len(lock["alias_collisions"]),
        "requested": len(inputs["days"]),
        "mature": len(rows["F00"]),
        "excluded": excluded,
        "blocked": {k: BLOCKED for k in plan["comparison_family"] if k not in policies},
        "status": "historical_replay_partial",
        "rank": "unverified",
    }
    if "F37" in policies:
        summary["missing"] = list(map(sum, zip(*lock["missing"].values())))
        summary["union_count"] = sum(int(r["union_n"]) for r in rows["F00"])
    write(stage / "summary.json", summary)
    (stage / "report.html").write_text(html(summary), encoding="utf8")
    write(
        stage / "manifest.json",
        {
            "evaluation_id": run_id,
            "plan": plan,
            "source": batch.name,
            "policies": lock["pools"],
            "ordered_routes": inputs["ordered_routes"],
            "input_sha256": digest(encode(inputs)),
            "diagnostics_sha256": digest(encode(lock)),
            "dataset_manifest_sha256": label_hash,
            "code_sha256": digest(Path(__file__).read_bytes()),
            "date": now(),
            "files": {p.name: digest(p.read_bytes()) for p in stage.iterdir()},
        },
    )
    target.parent.mkdir(exist_ok=True)
    stage.rename(target)
    return target / "report.html"


def simultaneous_hit_gaps(series, params):
    """Exploratory common 95% band across all paired hit differences in one period."""
    keys = sorted(series)
    matrix = np.array([series[k] for k in keys], dtype=float).T
    block = params["block"]
    n = len(matrix)
    require(n >= block and np.isfinite(matrix).all(), "Incomplete comparison")
    means = matrix.mean(axis=0)
    rng = np.random.Generator(np.random.PCG64(params["seed"]))
    starts = rng.integers(0, n - block + 1, size=(params["repeats"], (n + block - 1) // block))
    # All methods share block starts. Range is max absolute error over all pairs.
    prefix = np.vstack([np.zeros(len(keys)), matrix.cumsum(axis=0)])
    lengths = np.minimum(block, n - np.arange(starts.shape[1]) * block)
    draws = (prefix[starts + lengths] - prefix[starts]).sum(axis=1) / n
    radius = float(np.quantile(np.ptp(draws - means, axis=1), 0.95))
    return {k: (float(means.max() - v), radius) for k, v in zip(keys, means)}


def _audit_round(rows, days, policies):
    grouped = defaultdict(dict)
    for row in rows:
        key, d = row["policy"], row["date"]
        require(d not in grouped[key], f"Duplicate {key}/{d}")
        grouped[key][d] = row
    require(set(grouped) == set(policies), "Policy mismatch")
    for key, records in grouped.items():
        require(list(records) == list(days), f"Calendar mismatch {key}")
        for d, r in records.items():
            base = grouped["F00"][d]
            require(
                all(
                    r[k] == base[k]
                    for k in (
                        "eligible",
                        "reason",
                        "union_n",
                        "target_n",
                        "union_hits",
                        "baseline_id",
                    )
                ),
                f"Control mismatch {key}/{d}",
            )
            require(
                int(r["sent"]) == (int(r["union_n"]) if key == "F01" else 500), "Budget mismatch"
            )
            if r["eligible"] != "True":
                require(r["reason"] == "not_matured" and not r["hits"], "Unexpected exclusion")
                continue
            h, v, y, g = (int(r[k]) for k in ("hits", "valid_n", "target_n", "union_hits"))
            require(
                h + int(r["cut_hits"]) == g
                and g + int(r["missed_outside"]) == y
                and int(r["net_hits"])
                == h - int(base["hits"])
                == int(r["added_hits"]) - int(r["lost_hits"]),
                f"Hit mismatch {key}/{d}",
            )
            for field, value in zip(METRICS, (ratio(h, v), ratio(h, y), ratio(2 * h, v + y))):
                require(
                    (float(r[field]) if r[field] else None) == value, f"{field} mismatch {key}/{d}"
                )
    return grouped


def compare_rounds(path):
    """Recompute the historical leaderboard from pinned paired daily reports."""
    plan = read(path)
    code = digest(Path(__file__).read_bytes())
    uid = digest(encode([plan, code]))[:16]
    target = ROOT / "evaluations" / uid
    reference = None
    all_rows = {}
    origins = {}
    periods = {}
    for rid, checksum in plan["sources"].items():
        require(
            len(rid) == 16 and all(c in "0123456789abcdef" for c in rid), "Invalid evaluation ID"
        )
        folder = target.parent / rid
        m = read(folder / "manifest.json", checksum)
        require(m["evaluation_id"][:16] == rid, "Wrong evaluation ID")
        inputs = read(ROOT / "pools" / m["source"] / "inputs.json", m["input_sha256"])
        cfg = inputs.pop("plan")
        if "F37" in m["plan"]["policies"]:
            for key in (
                "policy_version",
                "policies",
                "comparison_family",
                "rules",
                "capacity_policy",
            ):
                cfg[key] = m["plan"][key]
        inputs.pop("code")
        signature = digest(
            encode(
                [
                    inputs,
                    m["dataset_manifest_sha256"],
                    [
                        cfg[k]
                        for k in (
                            "budget",
                            "periods",
                            "label_version",
                            "bootstrap",
                            "acceptance",
                            "skill_version",
                        )
                    ],
                ]
            )
        )
        require(reference in (None, signature) and cfg == m["plan"], "Incompatible input snapshots")
        reference = signature
        for name in ("daily.csv", "report.html", "summary.json"):
            require(
                digest((folder / name).read_bytes()) == m["files"][name],
                f"Checksum mismatch {rid}/{name}",
            )
        summary = read(folder / "summary.json")
        with (folder / "daily.csv").open(encoding="utf-8-sig", newline="") as handle:
            groups = _audit_round(csv.DictReader(handle), inputs["days"], cfg["policies"])
        for key, rows in groups.items():
            if key in all_rows:
                for d, r in rows.items():
                    old = all_rows[key][d]
                    require(
                        all(
                            r[k] == old[k]
                            for k in (
                                "eligible",
                                "sent",
                                "valid_n",
                                "hits",
                                "union_n",
                                "target_n",
                                "union_hits",
                                "added",
                                "displaced",
                                "added_hits",
                                "lost_hits",
                                "net_hits",
                            )
                        ),
                        f"Repeated policy mismatch {key}/{d}",
                    )
                continue
            origins[key] = rid
            all_rows[key] = rows
            for period, group in summary["periods"].items():
                stats = group["methods"][key]
                live = [
                    r
                    for d, r in rows.items()
                    if r["eligible"] == "True" and period[:4] <= d[:4] <= period[-4:]
                ]
                require(len(live) == stats["days"], "Maturity mismatch")
                for field in (*METRICS, "hits", "net_hits", "sent"):
                    value = avg([float(r[field]) for r in live if r[field]])
                    require(abs(stats[field] - value) < 1e-10, "Summary mismatch")
                require(
                    stats["total_retention"]
                    == ratio(
                        sum(int(r["hits"]) for r in live), sum(int(r["union_hits"]) for r in live)
                    ),
                    "Retention mismatch",
                )
                stats["worst_year"] = min(
                    (v["net_hits"], year) for year, v in stats["years"].items() if v["days"]
                )
                stats["holm"] = group["holm"].get(key)
                periods.setdefault(period, {})[key] = stats
        if summary.get("dynamic"):
            dyn = (folder / "dynamic.csv").read_bytes()
            require(digest(dyn) == m["files"]["dynamic.csv"], "Dynamic checksum")
            dynamic = summary["dynamic"]
            origins["F10"] = rid
        print("Verified", rid, flush=True)
    require(set(all_rows) == set(plan["names"]) and "F10" in origins, "Incomplete comparison")
    for period, methods in periods.items():
        series = {
            k: [
                int(r["hits"])
                for d, r in rows.items()
                if period[:4] <= d[:4] <= period[-4:] and r["eligible"] == "True"
            ]
            for k, rows in all_rows.items()
            if k != "F01"
        }
        for k, (gap, radius) in simultaneous_hit_gaps(series, cfg["bootstrap"]).items():
            methods[k]["gap_to_leader"] = gap
            methods[k]["radius"] = radius
    result = dict(
        periods=periods,
        dynamic=dynamic,
        origins=origins,
        routes=summary["routes"],
        excluded=summary["excluded"],
        requested=summary["requested"],
        mature=summary["mature"],
        status="historical_replay_partial",
        blocked={
            **dict.fromkeys(["F04", "F05", "F06", "F08"], BLOCKED),
            "F09": "缺交易日行业成员首次可见及修订版本",
            "F11": "缺历史标签版本、融合训练集及 Forge 滚动模型和推理校验",
        },
    )
    if target.exists():
        previous = read(target / "manifest.json")
        require(
            previous["plan"] == plan
            and previous["code_sha256"] == code
            and all(
                digest((target / name).read_bytes()) == sha
                for name, sha in previous["files"].items()
            ),
            "Corrupt comparison",
        )
        return target / "report.html"
    page = _comparison_html(result, plan)
    stage = ROOT / "staging" / uuid.uuid4().hex
    stage.mkdir(parents=True)
    fields = list(next(iter(all_rows["F00"].values())))
    with (stage / "daily.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["evaluation", *fields], extrasaction="ignore")
        writer.writeheader()
        for d in inputs["days"]:
            for k in sorted(all_rows):
                writer.writerow(dict(evaluation=origins[k], **all_rows[k][d]))
    (stage / "dynamic.csv").write_bytes(dyn)
    write(stage / "summary.json", result)
    (stage / "report.html").write_text(page, encoding="utf8")
    write(
        stage / "manifest.json",
        dict(
            evaluation_id=uid,
            plan=plan,
            code_sha256=code,
            input_signature=reference,
            dataset_manifest_sha256=m["dataset_manifest_sha256"],
            bootstrap=cfg["bootstrap"],
            skill_version=cfg["skill_version"],
            date=now(),
            files={p.name: digest(p.read_bytes()) for p in stage.iterdir()},
        ),
    )
    stage.rename(target)
    return target / "report.html"


def _comparison_html(result, plan):
    parts = [
        """<!doctype html><html lang="zh"><meta charset="utf-8">
<title>融合全景 · 七轮对照</title>
<style>body{font:15px/1.6 system-ui;color:#173750;background:#f3f6fa;margin:3%}
table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:7px;white-space:nowrap;border-bottom:1px solid #dee8ef}
th{position:sticky;top:0;color:white;background:#133250}td:first-child,th:first-child{text-align:left}
tr:hover{background:#eef8f7}a,h2,strong{color:#08665e}section{overflow:auto;max-height:80vh}
b{display:inline-block;background:#149488;height:10px;margin-left:8px}
summary{cursor:pointer}article{background:white;border-left:5px solid #149488;padding:12px}</style>
<h1>九路召回融合 · 七轮全景</h1>
<article>37 项登记 ｜ 29 项固定 500 只（含 F00） ｜ 2 项容量对照 ｜ 6 项缺数据
<br>按日均输出命中降序（同日集等价于累计命中降序），同值并列。输出目标股留存比例 = 输出命中目标股总数 ÷ 实际输出股票总数。输入目标股留存比例 = 输出命中目标股总数 ÷ 输入命中目标股总数。上限仅适用于标准融合方案，容量对照按实际数量计算。P、R、F1 按交易日等权。点击列名可排序。</article>"""
    ]
    parts.append(
        f"<p>冻结 {result['requested']} 日，成熟 {result['mature']} 日。未成熟日 {', '.join(result['excluded'])}。两段均参与选型。原轮询保持不变。</p>"
    )
    parts.append(
        "<p>净增相对 F00。配对区间用 20 日移动区块、2,000 次、PCG64 种子 20261229。Holm 按原轮次分期校正。另对全榜所有两两差值取重采样最大绝对误差的 95% 分位，差距小于该值时无法确认优劣。</p>"
    )
    if "F37" in plan["names"]:
        n = len(plan["names"]) - 1
        parts[0] = (
            parts[0]
            .replace("七轮", f"{len(plan['sources'])} 轮")
            .replace("37 项登记 ｜ 29 项", f"{n + 8} 项已纳入全景登记 ｜ {n} 项")
        )
        parts.append(
            "<p>F37 起的模型相关方案复用 N-08 分数，模拟截止 23:59:59。其他方法使用 18:00 名单。按同一日终决策比较，无法证明新增方法在 18:00 可用。</p>"
        )
    for period in sorted(result["periods"], reverse=True):
        methods = result["periods"][period]
        order = sorted(set(methods) - {"F01"}, key=lambda k: (-methods[k]["hits"], k))
        best = methods[order[0]]
        parts.append(
            f"<h2>{period} · {best['days']} 日</h2><article>日均输出命中最高 <strong>{order[0]} {best['hits']:.3f} 只</strong>，领先次席 {methods[order[1]]['gap_to_leader']:.3f} 只。全榜同时区间半宽 {best['radius']:.3f} 只。"
        )
        passed = [
            k
            for k in order
            if methods[k]["total_retention"] >= 0.85
            and methods[k]["precision"] >= 0.185
            and methods[k]["net_hits"] >= 5
            and methods[k]["ci"]["net_hits"][0] > 0
        ]
        parts.append(
            f" 达到辅助验收门槛 {len(passed)} 项。榜首距 85% 输入目标股留存比例、18.5% 精度、日增 5 只分别差 {85 - best['total_retention'] * 100:.3f} pp、{18.5 - best['precision'] * 100:.3f} pp、{5 - best['net_hits']:.3f} 只。另需区间下限大于零。</article>"
        )
        rows = []
        for k in order:
            v = methods[k]
            rank = 1 + sum(methods[j]["hits"] > v["hits"] for j in order)
            rows.append(
                [
                    f"{rank:02}  {k} {plan['names'][k]}",
                    v["totals"]["hits"],
                    v["hits"],
                    f"{v['net_hits']:+.3f}",
                    " ~ ".join(f"{n:.3f}" for n in v["ci"]["net_hits"]),
                    pct(ratio(v["totals"]["hits"], v["totals"]["sent"])),
                    *[pct(v[f]) for f in ("total_retention", *METRICS)],
                    v["added_hits"],
                    v["lost_hits"],
                    v["worst_year"][1],
                    v["worst252"][0],
                    pct(v["positive252"]),
                    v["holm"],
                ]
            )
        grid = table(
            "排名及方法 累计输出命中 日均输出命中 日净增 净增95%区间 输出目标股留存比例（最多500只） 输入目标股留存比例（最多800只） Precision Recall F1 带入 挤出 最差年 最差252日 正窗口占比 Holm",
            rows,
        )
        parts.append("<section>" + grid + "</section>")
        parts.append("<h3>容量对照 · 增发不计作算法提升</h3>")
        dyn = result["dynamic"][period]
        parts.append(
            table(
                "方法 日发送 日命中 Precision Recall F1 相对固定轮询日净增",
                [
                    [k, v["sent"], v["hits"], *[pct(v[f]) for f in METRICS], v["net_hits"]]
                    for k, v in [(k, methods[k]) for k in ("F00", order[0], "F01")]
                ]
                + [
                    [
                        "F10 动态",
                        dyn["F10"]["control_sent"],
                        dyn["F10"]["hits"],
                        *[pct(dyn["F10"][f]) for f in METRICS],
                        dyn["fixed500"]["net_hits"],
                    ]
                ],
            )
        )
        parts.append(
            f"<p>F10 相对等总量轮询日增 {dyn['matched']['net_hits']:+.3f} 只。完整容量阶梯、同日等量与等总量区间见第七轮。</p>"
        )
    parts.append(
        "<h2>数据阻塞 · 未评价效果</h2>" + table("方案 仍需补齐", result["blocked"].items())
    )
    parts.append(
        "<h2>原始报告与逐路归因</h2>"
        + " · ".join(
            f'<a href="../{rid}/report.html">第{i}轮</a>'
            for i, rid in enumerate(plan["sources"], 1)
        )
    )
    parts.append(f"<p>{escape(str(result['routes']))}</p>")
    parts.append("""<p>报告模板 1.1.1 · 模拟截止与历史身份映射未通过生产 PIT 验收。缺独立前向、固定模型 Top20、延迟和内存验证。
<a href="daily.csv">逐日</a> · <a href="dynamic.csv">动态</a> · <a href="summary.json">分年及区间</a> · <a href="manifest.json">指纹</a></p>
<script>document.querySelectorAll('section th').forEach((th,i)=>{
i=th.cellIndex
th.style.cursor='pointer'
th.onclick=()=>{const body=th.closest('table').tBodies[0]
const dir=th.dataset.dir==='desc'?1:-1
th.dataset.dir=dir===1?'asc':'desc'
const val=r=>parseFloat(r.cells[i].textContent)
Array.from(body.rows).sort((a,b)=>Number.isNaN(val(a))-Number.isNaN(val(b))||dir*(val(a)-val(b))).forEach(r=>body.append(r))}})
</script></html>""")
    return "".join(parts)


def fusion_research_top_three(periods, rules):
    """仅在同批回放中选研究前三。不可在当日候选生成或发布配置中调用。"""
    recent = periods["2021–2025"]["methods"]
    earlier = periods["2016–2020"]["methods"]
    keys = list(rules)
    require(len(keys) >= 3 and len(set(keys)) == len(keys), "Invalid contenders")
    for group in (recent, earlier):
        ref = group["F51"]
        for key in keys:
            row = group[key]
            require(
                row["days"] == ref["days"] > 0
                and row["totals"]["sent"] == ref["totals"]["sent"]
                and row["totals"]["union_hits"] == ref["totals"]["union_hits"],
                "Incompatible fusion evaluation",
            )
    return sorted(
        keys,
        key=lambda key: (
            -recent[key]["totals"]["hits"],
            -earlier[key]["totals"]["hits"],
            key,
        ),
    )[:3]
