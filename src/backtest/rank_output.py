"""Local paths for standalone ranking runs, independent of the joint pipeline."""

import csv
import hashlib
import io
import json
import re
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path, PureWindowsPath

from recall.combine import FUSION_OUTPUT_CAP, round_robin_candidates

from .recall_pipeline.baseline_catalog import published_route_specs, validate_baseline_catalog


def _identifier(value: str) -> str:
    if (
        not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,127}", value)
        or PureWindowsPath(value).is_reserved()
    ):
        raise ValueError(f"Invalid ranking output identifier: {value!r}")
    return value


def prepare_rank_output(project_root: Path, model_id: str) -> Path:
    """Initialize shared pool and per-model parents without creating a dummy run."""
    if _identifier(model_id) == "pools":
        raise ValueError("pools is reserved for frozen pool manifests")
    output = project_root.resolve() / "output" / "rank_pipeline"
    runs = output / model_id / "runs"
    for path in (output / "pools", runs):
        if path.resolve() != path:
            raise ValueError(f"Redirected ranking output: {path}")
        path.mkdir(parents=True, exist_ok=True)
    return runs


def create_rank_run(project_root: Path, model_id: str, run_id: str) -> Path:
    """Reserve one fresh run. Never reuse or overwrite another run's evidence."""
    _identifier(run_id)
    run = prepare_rank_output(project_root, model_id) / run_id
    run.mkdir()
    for folder in ("rank/predictions", "rank/backtest", "evaluation_input", "evaluations"):
        (run / folder).mkdir(parents=True)
    return run


def _day_pool(day, pool_id, holdings, aliases, budget):
    """Merge stable IDs in round-robin order, retaining original route ranks."""
    iso = datetime.strptime(day, "%Y%m%d").date().isoformat()
    routes = list(holdings)
    lists = {}
    evidence = {}
    for route, raw in holdings.items():
        ranked = sorted(
            csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))), key=lambda x: int(x["rank"])
        )
        lists[route] = []
        seen = set()
        for r in ranked:
            if r["side"] == "bottom":
                continue
            n = len(lists[route]) + 1
            symbol = r["symbol"]
            if (
                r["side"] != "long"
                or r["factor"] != route
                or r["date"] != iso
                or n > 100
                or int(r["rank"]) != n
                or symbol in seen
                or not re.fullmatch("[0-9]{6}", symbol)
            ):
                raise ValueError(f"Invalid holding {day} {route} {n}")
            seen.add(symbol)
            sid = aliases.get(symbol, symbol)
            lists[route].append(sid)
            evidence.setdefault(sid, []).append((symbol, route, n))
    rows = []
    for rank, sid in enumerate(round_robin_candidates(lists, routes, budget), 1):
        items = sorted(evidence[sid], key=lambda x: (x[2], routes.index(x[1])))
        names = list(dict.fromkeys(x[0] for x in items))
        items = sorted(items, key=lambda x: (names.index(x[0]), routes.index(x[1])))
        rows.append(
            {
                "signal_date": day,
                "security_id": sid,
                "symbol": names[0],
                "pool_id": pool_id,
                "as_of": iso + "T18:00:00+08:00",
                "pool_rank": rank,
                "routes": [v[1] for v in items],
                "route_ranks": [v[2] for v in items],
            }
        )
    return rows


def _alignment(rows, axis, counts):
    for row in rows:
        entry = axis.get(row["security_id"])
        if entry is None:
            counts["unmapped"] += 1
            counts["missing_" + row["security_id"]] += 1
        else:
            counts["matched"] += 1
            counts[entry["reason"] or "eligible"] += 1
            counts["symbol_changed"] += int(entry["symbol"] != row["symbol"])


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_axis(meta, day):
    axis = {}
    path = meta / "universe/u002" / day / "securities.csv"
    with path.open(encoding="utf8") as f:
        for item in csv.DictReader(f):
            if item["signal_date"] != day or item["security_id"] in axis:
                raise ValueError(f"Invalid axis {day}")
            axis[item["security_id"]] = item
    return axis


def _write_pool_day(rows, path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Empty days must have the same column types as populated days.
    schema = pa.schema(
        [
            ("signal_date", pa.string()),
            ("security_id", pa.string()),
            ("symbol", pa.string()),
            ("pool_id", pa.string()),
            ("as_of", pa.string()),
            ("pool_rank", pa.int64()),
            ("routes", pa.list_(pa.string())),
            ("route_ranks", pa.list_(pa.int64())),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def _check_frozen(path, expected):
    if _sha(path) != expected:
        raise ValueError(f"Changed audit input: {path.name}")


def _audit_identity(target, old, meta, labels, days):
    """Post-freeze evidence only. Never change the pool, roster, or targets."""
    import pyarrow as pa
    import pyarrow.csv as pc
    import pyarrow.parquet as pq

    start = time.monotonic()
    review = json.loads((meta.parent / "manifest.json").read_bytes())
    _check_frozen(labels / "manifest.json", review["source_v2"])
    v2 = json.loads((labels / "manifest.json").read_bytes())["outputs"]
    _check_frozen(meta / "files.jsonl", review["files_sha256"])
    checks = {}
    with (meta / "files.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            item = json.loads(line)
            if item["path"].endswith(("/calendar.csv", "/securities.csv", "/audit/sources.jsonl")):
                if item["path"] in checks:
                    raise ValueError("Duplicate audit index key")
                checks[item["path"]] = item["sha256"]
    _check_frozen(meta / "calendar.csv", checks["metadata/calendar.csv"])
    source = meta / "audit/sources.jsonl"
    _check_frozen(source, checks["metadata/audit/sources.jsonl"])
    with source.open(encoding="utf8") as stream:
        outside = {r["day"]: set(r["unlisted"]) for r in map(json.loads, stream)}
    if list(outside) != days:
        raise ValueError("Audit calendar mismatch")
    gaps = {}
    for i, day in enumerate(days):
        if time.monotonic() - start > 900:
            raise TimeoutError("Roster audit deadline")
        if i % 500 == 0:
            print("roster", day, flush=True)
        name = day + ".parquet"
        path = target / name
        _check_frozen(path, old["files"][name]["sha256"])
        ids = pq.read_table(path, columns=["security_id"], use_threads=False).column(0).to_pylist()
        if len(set(ids)) != len(ids) or len(ids) != old["files"][name]["count"]:
            raise ValueError(f"Invalid pool keys {day}")
        key = f"metadata/universe/u002/{day}/securities.csv"
        _check_frozen(meta.parent / key, checks[key])
        axis = _read_axis(meta, day)
        if outside[day].intersection(axis):
            raise ValueError(f"Roster and minute audit disagree {day}")
        gaps[day] = set(ids).difference(axis)
    counts = Counter(with_label_row=0, without_label_row=0, unmapped=0, outside_roster=0)
    by_id = {}
    for number, month in enumerate(sorted({d[:6] for d in days if gaps[d] or outside[d]})):
        if number % 36 == 0:
            print("checking v2", month, flush=True)
        if time.monotonic() - start > 900:
            raise TimeoutError("Label audit deadline")
        key = f"labels/{month}.csv"
        _check_frozen(labels / key, v2[key])
        fields = ["signal_date", "security_id"]
        table = pc.read_csv(
            labels / key,
            read_options=pc.ReadOptions(use_threads=False),
            convert_options=pc.ConvertOptions(
                include_columns=fields, column_types={k: pa.string() for k in fields}
            ),
        )
        wanted = {d: gaps[d] | outside[d] for d in days if d.startswith(month)}
        hits = set()
        for d, sid in zip(*(table[k].to_pylist() for k in fields)):
            d = d.replace("-", "")
            if sid in wanted[d]:
                hits.add((d, sid))
        for d, missing in wanted.items():
            for sid in sorted(missing):
                in_v2 = (d, sid) in hits
                if sid in outside[d]:
                    counts["outside_roster"] += 1
                    counts["outside_with_label_row"] += int(in_v2)
                if sid in gaps[d]:
                    counts["unmapped"] += 1
                    counts["with_label_row" if in_v2 else "without_label_row"] += 1
                    counts["without_minute_evidence"] += int(sid not in outside[d])
                    record = by_id.setdefault(sid, dict(first=d, count=0, with_label_row=0))
                    record["last"] = d
                    record["count"] += 1
                    record["with_label_row"] += int(in_v2)
    return dict(
        pool_id=old["pool_id"],
        accepted_for_training=False,
        alignment=dict(counts),
        by_id=by_id,
        source_v2=review["source_v2"],
        index_sha256=review["files_sha256"],
    )


def replay_pool(config, config_path, build, verify_only=False, audit_targets=None):
    """Rebuild a research pool, or check an existing pool without writing it."""
    import pyarrow.parquet as pq

    if not config.baseline_catalog_root or not build:
        raise ValueError("rank-pool requires a baseline catalog and --rank-build")
    start = time.monotonic()
    catalog = Path(config.baseline_catalog_root)
    catalog_hash = _sha(catalog / "catalog.json")
    config_hash = _sha(config_path)
    meta = build / "review/metadata"
    with (meta / "calendar.csv").open(encoding="utf8") as f:
        days = [r["trade_date"] for r in csv.DictReader(f)]
    if (
        len(days) != 6301
        or days != sorted(set(days))
        or (days[0], days[-1]) != ("20000104", "20251231")
    ):
        raise ValueError("Invalid full-history calendar")
    specs = published_route_specs(config.factors)
    routes = [r["name"] for r in specs]
    budget = min(config.max_merged_candidates, FUSION_OUTPUT_CAP)
    if not routes or len(set(routes)) != len(routes) or budget < 1:
        raise ValueError("Invalid published routes or budget")
    pool_id = f"published{len(routes)}_{days[0]}_{days[-1]}_{catalog_hash[:10]}"
    base = Path(__file__).resolve().parents[2] / "output/rank_pipeline/pools"
    if base.resolve() != base:
        raise ValueError("Redirected pool")
    target = base / pool_id
    if verify_only or audit_targets is not None:
        old = json.loads((target / "manifest.json").read_bytes())
        if (
            old["pool_id"] != pool_id
            or old["routes"] != routes
            or old["catalog_sha256"] != catalog_hash
            or old["budget"] != budget
            or set(old["files"]) != {day + ".parquet" for day in days}
        ):
            raise ValueError("Different frozen pool")
        if audit_targets is not None:
            return _audit_identity(target, old, meta, audit_targets, days)
    elif target.exists():
        raise FileExistsError(target)
    alias_path = build / "quality/aliases.json"
    alias_hash = _sha(alias_path)
    aliases = json.loads(alias_path.read_bytes())
    print("Checking route hashes", flush=True)
    checked = validate_baseline_catalog(
        catalog,
        datetime.strptime(days[0], "%Y%m%d").date(),
        datetime.strptime(days[-1], "%Y%m%d").date(),
        specs,
    )
    folders = {k: Path(v["path"]) for k, v in checked["routes"].items()}
    hashes = {
        k: json.loads((v / "route_manifest.json").read_bytes())["files"] for k, v in folders.items()
    }
    counts = Counter()
    files = {}
    base.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=base) as temp:
        out = Path(temp) / pool_id
        if not verify_only:
            out.mkdir()
        for i, day in enumerate(days):
            if time.monotonic() - start > 3600:
                raise TimeoutError("Pool deadline")
            if i % 250 == 0:
                print("pool", day, flush=True)
            holdings = {}
            for route, folder in folders.items():
                key = day + ".csv"
                raw = (folder / "holdings" / key).read_bytes()
                if hashlib.sha256(raw).hexdigest() != hashes[route][key]:
                    raise ValueError(f"Changed route {route} {day}")
                holdings[route] = raw
            rows = _day_pool(day, pool_id, holdings, aliases, budget)
            name = day + ".parquet"
            path = (target if verify_only else out) / name
            if not verify_only:
                _write_pool_day(rows, path)
            files[name] = {"count": len(rows), "sha256": _sha(path)}
            if (verify_only and files[name] != old["files"][name]) or pq.read_table(
                path, use_threads=False
            ).to_pylist() != rows:
                raise ValueError(f"Pool drift {day}")
            _alignment(rows, _read_axis(meta, day), counts)
        if (config_hash, catalog_hash, alias_hash) != (
            _sha(config_path),
            _sha(catalog / "catalog.json"),
            _sha(alias_path),
        ):
            raise ValueError("Inputs changed during pool generation")
        result = {
            "pool_id": pool_id,
            "routes": routes,
            "budget": budget,
            "research_only": True,
            "as_of_simulated": True,
            "accepted_for_training": False,
            "catalog_sha256": catalog_hash,
            "config_sha256": config_hash,
            "aliases_sha256": alias_hash,
            "total_rows": sum(r["count"] for r in files.values()),
            "full_days": sum(r["count"] == budget for r in files.values()),
            "alignment": dict(counts),
            "rule": "bse_mapping_then_round_robin_candidates_first_symbol",
            "warmup_2000": "R21 uses 1999 daily bars; strict minute comparison starts in 2001",
        }
        if not verify_only:
            (out / "manifest.json").write_text(
                json.dumps({**result, "files": files}, indent=2), encoding="utf8"
            )
            out.rename(target)
        return result


def load_fusion_scores(manifest: Path, day: str, *, capacity: int, research: bool = False):
    """Recover selected route scores without querying Stage 1 or applying another cap."""
    from recall_fusion.pipeline import ROOT, load_day, read, require

    manifest = manifest.resolve()
    folder = manifest.parent
    batch = folder.parent
    require(
        manifest.name == "manifest.json" and batch.parent == ROOT / "pools", "Bad fusion manifest"
    )
    index = read(batch / "manifest.json")
    require(index["status"] == "complete" and folder.name in index["policies"], "Incomplete batch")
    meta = read(manifest, index["policies"][folder.name])
    require(
        meta["status"] == "complete"
        and meta["policy"] == folder.name
        and day in meta["days"]
        and re.fullmatch("[0-9]{8}", day),
        "Incomplete fusion day",
    )
    require(
        research
        or (meta["mode"] == "production" and meta["pit_verified"] and index["pit_verified"]),
        "Historical pool cannot feed production",
    )
    require(type(capacity) is int and capacity > 0, "Invalid rank capacity")
    data = load_day(batch, meta, day)
    candidates = data["candidates"]
    require(len(candidates) <= capacity, "Fusion exceeds rank capacity")
    selected = [row[1] for row in data["union"] if row[-1]]
    require(
        [row[1] for row in candidates] == selected and len(set(selected)) == len(selected),
        "Selection mismatch",
    )
    evidence = {}
    for dt, sid, _, route, _, side, _, rank, score in data["evidence"]:
        require(dt == day and side == "long", "Bad evidence")
        evidence.setdefault(sid, {}).setdefault(route, (rank, score))
    scores = {}
    for position, (dt, sid, symbol, pool, _, rank, names, ranks) in enumerate(candidates, 1):
        require(
            dt == day and pool == meta["pool_id"] and rank == position and symbol not in scores,
            "Wrong rank input",
        )
        source = evidence[sid]
        require(
            list(source) == names and [v[0] for v in source.values()] == ranks, "Source mismatch"
        )
        scores[symbol] = {route: record[1] for route, record in source.items()}
    return scores
