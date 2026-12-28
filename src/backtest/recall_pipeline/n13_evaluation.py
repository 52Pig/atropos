import csv
import json
import os
import shutil
import time
from pathlib import Path
import pandas as pd
from .n13_validation import digest, write
from .n12_residual_analysis import BASELINE_ROUTES
from .multi_route_metrics import compute


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def freeze(root, catalog):
    print(os.getpid(), time.ctime(), "freeze", flush=True)
    recall = root / "recall"
    holdings = recall / "holdings"
    audit = read(root / "audit.json")
    cfg = read(root / "plan.json")
    if (
        digest(root / "plan.json") != audit["plan"]
        or digest(root / "features.csv") != audit["features"]
    ):
        raise ValueError("audit mismatch")
    routes = read(catalog / "catalog.json")["routes"]
    if set(routes) != set(BASELINE_ROUTES) or any(
        r["status"] != "published" for r in routes.values()
    ):
        raise ValueError("catalog")
    holdings.mkdir(parents=True)
    frame = pd.read_csv(root / "features.csv", dtype={"symbol": str})
    groups = frame.sort_values(["date", "score", "symbol"], ascending=[True, False, True]).groupby(
        "date"
    )
    added = [f"n13_{v}_{k}" for v in cfg["versions"] for k in cfg["k"]]
    hashes = {}
    for name in added:
        (holdings / name).mkdir()
    for day in cfg["dates"]:
        df = groups.get_group(day) if day in groups.indices else frame.iloc[:0]
        for v in cfg["versions"]:
            rows = list(
                df.loc[df[v], ["symbol", "score"]].head(100).itertuples(index=False, name=None)
            )
            for k in cfg["k"]:
                name = f"n13_{v}_{k}"
                path = holdings / name / (day.replace("-", "") + ".csv")
                with path.open("x", encoding="utf-8-sig", newline="") as stream:
                    w = csv.writer(stream)
                    w.writerow(
                        "date symbol factor factor_status factor_version score rank side".split()
                    )
                    w.writerows(
                        (day, sym, name, "exploratory", "1.0", score, i, "long")
                        for i, (sym, score) in enumerate(rows[:k], 1)
                    )
                hashes[str(path.relative_to(holdings))] = digest(path)
    print("snapshot", len(hashes), time.ctime(), flush=True)
    for name in BASELINE_ROUTES:
        src = catalog / routes[name]["path"] / "holdings"
        (holdings / name).mkdir()
        for day in cfg["dates"]:
            path = holdings / name / (day.replace("-", "") + ".csv")
            shutil.copyfile(src / path.name, path)
            hashes[str(path.relative_to(holdings))] = digest(path)
    write(
        recall / "manifest.json",
        dict(
            run_id=root.name,
            status="complete",
            candidate_files_frozen_before_labels=True,
            config_fingerprint=audit["plan"],
            code_fingerprint=digest(Path(__file__)),
            data_fingerprint=digest(root / "audit.json"),
            added=added,
            base=BASELINE_ROUTES,
            input_files=hashes,
            catalog=digest(catalog / "catalog.json"),
        ),
    )


def evaluate(root, dataset):
    recall = root / "recall"
    manifest = read(recall / "manifest.json")
    print("verify", os.getpid(), time.ctime(), flush=True)
    for key, value in manifest["input_files"].items():
        if digest(recall / "holdings" / key) != value:
            raise ValueError(key)
    print("evaluate", time.ctime(), flush=True)
    print(
        compute(
            root,
            root / "report.csv",
            cap=500,
            dataset_root=dataset,
            baseline_routes=manifest["base"],
            added_routes=manifest["added"],
            seed=13,
            include_joint=False,
        ),
        time.ctime(),
    )
