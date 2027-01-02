"""独立日线通路的无标签审计、候选冻结及统一回测。各路只共享不可变输入。"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import io
import json
import hashlib
import inspect
import csv
import traceback

import numpy as np
import pandas as pd
from recall.daily_selection import WINDOW, main_board, prepare_window
from ..application.factory import build_data_source
from .baseline_catalog import validate_baseline_catalog, published_route_specs
from .config import RecallPipelineConfig
from .factors import build_factors
from .storage import fingerprint, sha256_file, write_json, write_csv, read_git_provenance

SEED = 20261219
FIELDS = "date symbol factor factor_status factor_version score rank side".split()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_panel(cfg):
    """逐文件读取已转换日线，批量对齐到转换清单的交易日。缺失保留 NaN，状态只向后生效。"""
    source = build_data_source(cfg.backtest)
    paths = [Path(p) for p in cfg.external_inputs]
    market = read_json(paths[0])
    days = [Path(x["path"]).stem[-8:] for x in market["partitions"]]
    days = [d for d in days if d <= cfg.end_date.strftime("%Y%m%d")]
    if days != sorted(set(days)):
        raise ValueError("Invalid trading calendar")
    dates = pd.to_datetime(days, format="%Y%m%d")
    symbols = sorted(
        s for s in source.available_symbols() if main_board(s) and s != cfg.backtest.benchmark
    )
    status = Path(cfg.backtest.sector_data_path)
    inputs = {}

    def load(path):
        raw = path.read_bytes()
        inputs[str(path)] = hashlib.sha256(raw).hexdigest()
        return pd.read_csv(io.BytesIO(raw), dtype={"symbol": str})

    for path in [*paths, Path(cfg.backtest.corporate_actions_path)]:
        inputs[str(path)] = sha256_file(path)
    # 状态表按变更日存储，首条记录以前保持未知，禁止未来回填。
    st = load(status)
    if not st.is_st.isin([True, False]).all():
        raise ValueError("Invalid ST metadata")
    st["date"] = pd.to_datetime(st.date)
    state = st.pivot(index="date", columns="symbol", values="is_st").astype(float)
    state = (
        state.reindex(index=dates.union(state.index), columns=symbols).ffill().loc[dates].to_numpy()
    )
    bars = np.full((len(days), len(symbols), 8), np.nan)
    for j, s in enumerate(symbols):
        frame = load(Path(cfg.backtest.data_root) / f"{s}.csv").set_index("date")
        frame.index = pd.to_datetime(frame.index)
        bars[:, j] = frame.reindex(dates)[
            "open high low close volume amount adj_factor prev_close".split()
        ].to_numpy(float)
        if j % 500 == 0:
            print("daily files", j, len(symbols), flush=True)
    cap = np.full(state.shape, np.nan)
    start = dates.searchsorted(pd.Timestamp(cfg.start_date))
    if start < WINDOW - 1:
        raise ValueError("Insufficient warmup")
    for i in range(start, len(days)):
        snap = load(Path(cfg.backtest.point_in_time_fundamentals_path) / (days[i] + ".csv"))
        if not snap.date.eq(dates[i].date().isoformat()).all():
            raise ValueError("Wrong effective date")
        cap[i] = snap.set_index("symbol").market_cap.reindex(symbols).to_numpy(float) / 1e8
    normal = state == 0
    print("audit", len(symbols), len(days) - start, "signal days", flush=True)
    return dates, start, symbols, bars, normal, cap, inputs


def session(data, i):
    """仅切出截至 i 的连续 70 日。流通市值直接用当天生效的快照。"""
    _, _, symbols, bars, normal, cap, _ = data
    window = slice(i - WINDOW + 1, i + 1)
    return prepare_window(bars[window], normal[window], cap[i], symbols)


def freeze(cfg, data, baseline, provenance):
    """先登记规则和输入指纹，再生成本路独立 CSV。完成前不读取 v2。"""
    (factor,) = build_factors(cfg.factors)
    (spec,) = cfg.factors
    dates, start, symbols, bars, normal, cap, inputs = data
    route = factor.name
    code = [
        Path(__file__),
        Path(inspect.getfile(factor.score)),
        Path(inspect.getfile(prepare_window)),
    ]
    minute_hashes = {}
    if spec.get("params", {}).get("minute_data_root"):
        partitions = read_json(Path(cfg.external_inputs[0]))["partitions"]
        minute_hashes = {Path(p["path"]).stem[-8:]: p["sha256"] for p in partitions}
        code.extend(Path(inspect.getfile(dep)) for dep in factor.minute_dependencies)
    source_hash = {p.name: sha256_file(p) for p in code}
    info = dict(
        **provenance,
        code_fingerprint=fingerprint(source_hash),
        sources=source_hash,
        config_fingerprint=fingerprint(cfg.to_dict()),
        data_fingerprint=fingerprint(inputs),
        route_name=route,
        route_version=spec["version"],
        seed=SEED,
        baseline=baseline,
        cap=cfg.max_merged_candidates,
        k=factor.top_k,
        window=WINDOW,
        holm_family_size=len(provenance["comparison_family"]),
    )
    run_id = fingerprint(info)[:16]
    run = Path(cfg.output_root) / route / run_id
    root = run / "recall"
    out = root / "holdings" / route
    out.mkdir(parents=True, exist_ok=False)
    info.update(
        run_id=run_id,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        input_files=inputs,
        research_notes=[
            f"{cfg.start_date} 至 {cfg.end_date} 历史研究，非独立前向验证。市值供应商修订链未验证。"
        ],
    )
    if minute_hashes:
        info["research_notes"] = [
            f"{cfg.start_date} - {cfg.end_date} historical replay, no forward validation.",
            "After-close signal. PIT partitions verified against daily conversion SHA-256.",
        ]
    write_json(root / "freeze.json", info)
    print("frozen parameters", run, flush=True)
    files = {}
    stats = []
    for i in range(start, len(dates)):
        day = dates[i].date()
        panel = session(data, i)
        if minute_hashes:
            panel["signal_date"] = day
            panel["minute_sha256"] = minute_hashes[day.strftime("%Y%m%d")]
        picks = factor.select(panel)
        path = out / f"{day:%Y%m%d}.csv"
        with path.open("x", encoding="utf-8", newline="") as stream:
            w = csv.writer(stream)
            w.writerow(FIELDS)
            for rank, (s, score) in enumerate(picks.items(), 1):
                w.writerow([day, s, route, spec["status"], spec["version"], score, rank, "long"])
        files[path.name] = sha256_file(path)
        idx = slice(i - WINDOW + 1, i + 1)
        missing = ~np.isfinite(bars[idx, :, 0]).all(axis=0)
        bad_state = ~normal[idx].all(axis=0) & ~missing
        invalid = ~panel["eligible"] & ~missing & ~bad_state
        missing_cap = panel["eligible"] & ~(np.isfinite(cap[i]) & (cap[i] > 0))
        rejects = dict(
            missing_session=int(missing.sum()),
            st_or_unknown=int(bad_state.sum()),
            bad_bar=int(invalid.sum()),
        )
        if minute_hashes:
            rejects.update(factor.minute_rejects)
        if route.startswith(("n15_", "n16_", "n17_")):
            rejects["missing_cap"] = int(missing_cap.sum())
        stats.append(
            dict(
                signal_date=str(day),
                symbols=len(symbols),
                eligible=len(symbols) - sum(rejects.values()),
                candidates=len(picks),
                rejected_reasons=json.dumps(rejects),
            )
        )
        if len(files) % (50 if minute_hashes else 300) == 0:
            print(route, len(files), flush=True)
    write_csv(root / "coverage.csv", list(stats[0]), stats)
    write_json(
        root / "route_manifest.json",
        dict(**info, status=spec["status"], files=files, signal_days=len(files)),
    )
    write_json(
        root / "factor_catalog.json",
        [dict(name=k, version=v["version"]) for k, v in baseline.items()] + [spec],
    )
    write_json(
        root / "manifest.json",
        dict(
            **info,
            status="complete",
            route_manifest_sha256=sha256_file(root / "route_manifest.json"),
        ),
    )
    print("READY", run, flush=True)
    return run


def run_daily(config_paths, baseline_config):
    """批量只共享只读行情。每个策略拥有独立的清单、拒绝统计和运行 ID。"""
    configs = [RecallPipelineConfig.from_json(path) for path in config_paths]
    cfg = configs[0]
    published = published_route_specs(RecallPipelineConfig.from_json(baseline_config).factors)
    # 已发布通路单独复验时剔除自身，避免对照组重复包含待评通路。
    names = {c.pipeline_id for c in configs}
    if any(f["name"] in names for f in published):
        if len(configs) != 1:
            raise ValueError("Replay a published route separately from other comparisons")
        published = [f for f in published if f["name"] not in names]
    if not published:
        raise ValueError("No published comparison routes")
    for c in configs:
        if (
            (
                c.backtest != cfg.backtest
                and (
                    c.backtest.data_root != cfg.backtest.data_root
                    or c.start_date != cfg.start_date
                    or c.end_date != cfg.end_date
                    or c.external_inputs != cfg.external_inputs
                    or c.backtest.sector_data_path != cfg.backtest.sector_data_path
                    or c.backtest.point_in_time_fundamentals_path
                    != cfg.backtest.point_in_time_fundamentals_path
                )
            )
            or c.baseline_catalog_root != cfg.baseline_catalog_root
            or c.factors[0]["name"] != c.pipeline_id
            or c.backtest.price_adjustment != "raw"
            or c.backtest.volume_unit != "shares"
        ):
            raise ValueError("Inconsistent daily route configuration")
    validated = validate_baseline_catalog(
        cfg.baseline_catalog_root, cfg.start_date, cfg.end_date, published
    )
    baseline = validated["routes"]
    for entry in baseline.values():
        entry["sha256"] = sha256_file(Path(entry["path"]) / "route_manifest.json")
    data = load_panel(cfg)
    dates, start, symbols, bars, normal, cap, inputs = data
    manifest = read_json(Path(next(iter(baseline.values()))["path"]) / "route_manifest.json")
    expected = sorted(
        k
        for k in manifest["files"]
        if cfg.start_date.strftime("%Y%m%d") <= k[:8] <= cfg.end_date.strftime("%Y%m%d")
    )
    if expected != [f"{d:%Y%m%d}.csv" for d in dates[start:]]:
        raise ValueError("Signal dates disagree with validated baseline")
    # 全期逐日检查覆盖，不看未来标签或目标数。保持数组只读，防止并行通路互相修改。
    for a in (bars, normal, cap):
        a.flags.writeable = False
    usable = normal & np.isfinite(bars).all(axis=2) & (bars > 0).all(axis=2)
    audit = dict(
        days=len(expected),
        symbols=len(symbols),
        normal_rows=int(usable[start:].sum()),
        missing_cap=int((usable[start:] & ~(cap[start:] > 0)).sum()),
    )
    print("UNLABELLED", audit, flush=True)
    if not usable[start:].any(axis=1).all():
        raise ValueError("Missing valid daily cross-section")
    provenance = dict(
        **read_git_provenance(Path.cwd()),
        audit=audit,
        comparison_family=[c.pipeline_id for c in configs],
    )
    failures = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        tasks = {
            executor.submit(freeze, c, data, baseline, provenance): c.pipeline_id for c in configs
        }
        for task in as_completed(tasks):
            try:
                task.result()
            except Exception:
                traceback.print_exc()
                failures.append(tasks[task])
    if failures:
        raise RuntimeError(f"Failed routes: {failures}")


def evaluate(run):
    """独立核验候选和九路发布清单，逐字节复制本次送评日文件，不修改任何上游数据。"""
    from .multi_route_metrics import compute

    root = run / "recall"
    manifest = read_json(root / "manifest.json")
    frozen = root / "route_manifest.json"
    if sha256_file(frozen) != manifest["route_manifest_sha256"]:
        raise ValueError("Changed route manifest")
    files = read_json(frozen)["files"]
    route = manifest["route_name"]
    for filename, checksum in files.items():
        if sha256_file(root / "holdings" / route / filename) != checksum:
            raise ValueError(f"Changed frozen candidate file {filename}")
    for name, entry in manifest["baseline"].items():
        source = Path(entry["path"])
        target = root / "holdings" / name
        target.mkdir(exist_ok=True)
        path = source / "route_manifest.json"
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Changed baseline {name}")
        hashes = read_json(path)["files"]
        for filename in files:
            raw = (source / "holdings" / filename).read_bytes()
            if hashlib.sha256(raw).hexdigest() != hashes[filename]:
                raise ValueError(f"Changed baseline {name} {filename}")
            (target / filename).write_bytes(raw)
    print("EVALUATE", route, flush=True)
    return compute(
        run,
        run / "evaluations" / "recall_report.csv",
        cap=manifest["cap"],
        baseline_routes=list(manifest["baseline"]),
        added_routes=[route],
        include_joint=False,
        seed=SEED,
    )
