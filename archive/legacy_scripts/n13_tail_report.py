"""Replay N13 research inputs, freeze separate holdings and run the shared report."""

import csv
import hashlib
import json
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
from backtest.recall_pipeline.baseline_catalog import validate_baseline_catalog
from backtest.recall_pipeline.multi_route_metrics import compute, DEFAULT_RANDOM_SEED

ROOT = Path("output/recall_pipeline")
SOURCE = ROOT / "n13_current_7_route_2021_2025"
CONFIG = Path("config/recall_pipeline.local.json")
NAME = "n13_5258_tail"
CAT = ROOT / "baseline_catalog/2021_2025"
OLD = (
    ROOT
    / "n12_h1_range_expansion/runs/n12_h1_20160104_20201231_bb5a7ce2/evaluation_input/recall/holdings"
)


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(p, data):
    with p.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def check(ok, what):
    if not ok:
        raise ValueError(str(what))


def audit(period, run):
    root = run / "recall"
    root.mkdir(parents=True, exist_ok=True)
    check(
        not (run / "audit.json").exists() and not (root / "manifest.json").exists(),
        "already audited",
    )
    factors = [
        x
        for x in read(CONFIG)["recall_pipeline"]["factors"]
        if x["status"] == "published" and x["name"] != NAME
    ]
    routes = [x["name"] for x in factors]
    check(routes == read(SOURCE / "independent500_5353/plan.json")["routes"], "baseline changed")
    files = {}
    for k in [1540, 2124, 4310, 5353] + (["974b"] if period == "recent" else []):
        p = SOURCE / f"independent500_{k}/{period}.npz"
        files[str(p)] = sha(p)
        check(files[str(p)] == read(p.with_suffix(".json"))[0], p)
        with np.load(p) as z:
            if k == 1540:
                days = z["days"]
                pool = z["pool"]
                check((pool.sum(1) >= 500).all() and (days[1:] > days[:-1]).all(), "pool")
            check(np.array_equal(days, z["days"]), p)
            if k == 5353:
                check(not (pool & z["ranks"].any(1)).any(), "baseline overlap")
            if k == 2124:
                check(np.array_equal(pool, z["stats"][:, 0] > 0), "pool mismatch")
    panel = SOURCE / ("discovery06/panel.npz" if period == "recent" else "discovery23/early.npz")
    files[str(panel)] = sha(panel)
    check(files[str(panel)] == read(SOURCE / "round60/plan.json")[period], panel)
    with np.load(panel) as z:
        check(
            np.array_equal(z["days"], days)
            and np.array_equal(
                z["symbols"], np.load(SOURCE / f"retained_top3/{period}_symbols.npy")
            ),
            "panel axis",
        )
    if period == "recent":
        validate_baseline_catalog(
            CAT, date.fromisoformat(str(days[0])), date.fromisoformat(str(days[-1])), factors
        )
    digest = hashlib.sha256()
    print("checking baseline", period, flush=True)
    for route in routes:
        (root / "holdings" / route).mkdir(parents=True, exist_ok=True)
    for i, day in enumerate(days):
        if i % 200 == 0:
            print(day, flush=True)
        for route in routes:
            filename = day.replace("-", "") + ".csv"
            base = CAT / "routes" / route / "holdings" if period == "recent" else OLD / route
            raw = (base / filename).read_bytes()
            digest.update(raw)
            dst = root / "holdings" / route / filename
            if dst.exists():
                check(dst.read_bytes() == raw, dst)
            else:
                dst.write_bytes(raw)
    check(
        digest.hexdigest() == read(SOURCE / f"independent500_5353/{period}.json")[1][2],
        digest.hexdigest(),
    )
    plan = dict(
        period=period,
        panel=str(panel),
        routes=routes,
        baseline_digest=digest.hexdigest(),
        input_files=files,
        config_fingerprint=sha(CONFIG),
        start=days[0],
        end=days[-1],
        days=len(days),
        k=100,
        cap=500,
        seed=DEFAULT_RANDOM_SEED,
        anchor="steadyTilt",
        weight=400,
        window=21,
        mode="additional",
        route=NAME,
    )
    save(run / "audit.json", plan)
    print("audit complete", period)


def freeze(period, run):
    from recall import recall_n13_tail as tail

    root = run / "recall"
    plan = read(run / "audit.json")
    check(
        plan["period"] == period and plan["config_fingerprint"] == sha(CONFIG),
        "configuration changed",
    )
    for path, digest in plan["input_files"].items():
        check(sha(Path(path)) == digest, path)
    check(
        (tail.LIMIT, tail.WINDOW, tail.WEIGHT) == (plan["k"], plan["window"], plan["weight"]),
        "parameters",
    )
    code = sha(Path(tail.__file__))
    anchor_plan = SOURCE / "independent500_4310/plan.json"
    index = read(anchor_plan)["names"].index(plan["anchor"])
    check(index == 7, "changed anchor")
    save(
        run / "freeze.json",
        dict(
            **plan, code_fingerprint=code, runner=sha(Path(__file__)), anchor_plan=sha(anchor_plan)
        ),
    )

    def load(k, key):
        with np.load(SOURCE / f"independent500_{k}/{period}.npz") as z:
            return z[key]

    with np.load(plan["panel"]) as z:
        days, symbols, bars = z["days"], z["symbols"], z["data"]
    check(len(bars) == len(days) + 61, "history alignment")
    if period == "recent":
        with np.load(SOURCE / "independent500_974b/recent.npz") as z:
            bars[61:, z["allcol"], :7] = z["combined"]
    pool = load(1540, "pool")
    stats = load(2124, "stats")
    anchors = load(4310, "orders")[:, index]
    dest = root / "holdings" / NAME
    dest.mkdir()
    results = []
    for i, day in enumerate(days):
        if i % 200 == 0:
            print("select", day, flush=True)
        ids, scores = tail.select_tail(
            bars[i + 41 : i + 62, :, :7], stats[i, :3], anchors[i], pool[i]
        )
        results.append(ids)
        with (dest / (day.replace("-", "") + ".csv")).open("x", encoding="utf8", newline="") as f:
            w = csv.writer(f)
            w.writerow("date symbol factor factor_status factor_version score rank side".split())
            for rank, (col, score) in enumerate(zip(ids, scores, strict=True), 1):
                w.writerow([day, symbols[col], NAME, "exploratory", "1.0.0", score, rank, "long"])
    ref = SOURCE / "tail_top100" / f"{period}.npz"
    check(sha(ref) == read(ref.parent / "manifest.json")["files"][period]["output"], ref)
    with np.load(ref) as z:
        for actual, expected in [
            (days, z["days"]),
            (symbols, z["symbols"]),
            (results, z["orders"]),
        ]:
            np.testing.assert_array_equal(actual, expected)
    files = {f.name: sha(f) for f in sorted(dest.glob("*.csv"))}
    save(
        root / "route_manifest.json",
        dict(
            route_name=NAME,
            status="exploratory",
            route_version="1.0.0",
            files=files,
            signal_days=len(days),
        ),
    )
    save(
        root / "factor_catalog.json",
        [x for x in read(CONFIG)["recall_pipeline"]["factors"] if x["name"] in plan["routes"]]
        + [dict(name=NAME, version="1.0.0")],
    )

    def git(*args):
        return subprocess.check_output(["git", *args], timeout=15).decode().strip()

    save(
        root / "manifest.json",
        dict(
            status="complete",
            run_id=f"{NAME}_{run.parent.name}_{period}",
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            git_commit=git("rev-parse", "HEAD"),
            git_worktree_dirty=bool(git("status", "--porcelain")),
            code_fingerprint=code,
            data_fingerprint=sha(run / "freeze.json"),
            input_files=plan["input_files"],
            config_fingerprint=plan["config_fingerprint"],
            route_sha256=sha(root / "route_manifest.json"),
            research_notes=[
                "N13 Tail 研究样本。单路每日最多 100 只，七路与八路按 B=500 自然合并。两段历史均参与选型，未验证独立样本外效果。",
                "使用归档的 4310 名次与 2124 分位。历史行情首次可用时间与修订链仍未完全验证。",
            ],
        ),
    )
    print("frozen", len(days), flush=True)


def report(run):
    root = run / "recall"
    m = read(root / "manifest.json")
    check(
        sha(run / "freeze.json") == m["data_fingerprint"]
        and sha(root / "route_manifest.json") == m["route_sha256"],
        "manifest",
    )
    plan = read(run / "freeze.json")
    files = read(root / "route_manifest.json")["files"]
    digest = hashlib.sha256()
    for fn, expected in sorted(files.items()):
        for route in plan["routes"]:
            digest.update((root / "holdings" / route / fn).read_bytes())
        check(sha(root / "holdings" / NAME / fn) == expected, fn)
    check(digest.hexdigest() == plan["baseline_digest"], "baseline changed")
    print("evaluating", run, flush=True)
    print(
        compute(
            run,
            run / "evaluations/recall_report.csv",
            cap=plan["cap"],
            baseline_routes=plan["routes"],
            added_routes=[NAME],
            seed=plan["seed"],
        ),
        flush=True,
    )


if __name__ == "__main__":
    mode, period, tag = sys.argv[1:]
    run = ROOT / NAME / tag / period
    if mode == "audit":
        audit(period, run)
    elif mode == "freeze":
        freeze(period, run)
    elif mode == "report":
        report(run)
    else:
        raise ValueError(mode)
