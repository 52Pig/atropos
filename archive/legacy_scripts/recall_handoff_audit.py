"""Offline handoff audit. Inputs are score artifacts and unlabeled partitions only."""

from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from recall import recall_n08_lightgbm, recall_n14_genetic_programming  # noqa: E402


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(ok, context):
    if not ok:
        raise ValueError(context)


def read(p):
    return json.loads(p.read_bytes())


def top(x):
    return np.argsort(-x, kind="stable")[:100]


def main(root, models, out, lightgbm_root=None):
    out.mkdir(parents=True, exist_ok=False)
    meta = read(root / "manifest.json")
    fields = read(root / "feature_schema.json")["fields"]

    def fetch(section, month):
        key = f"{section}/{month}.parquet"
        p = root / key
        check(sha(p) == meta["files"][key], key)
        data = pq.read_table(p)
        check(data.column_names == ["signal_date", "symbol", "as_of", *fields], key)
        return data

    formula_root = models / "n14"
    lightgbm_root = lightgbm_root or models / "n08_lightgbm_v2"
    check(
        read(lightgbm_root / "result.json")["passed_all_folds"] == ["lgb"],
        "unexpected model release",
    )
    check(read(lightgbm_root / "freeze.json")["features"] == fields, "feature order")
    routes = ["lgb", "vol_20", "genetic_programming", "random"]
    for route in routes:
        (out / route).mkdir()
    summary = {
        "status": "unlabeled_only",
        "code": sha(Path(__file__)),
        "genetic_programming_code": sha(Path(recall_n14_genetic_programming.__file__)),
        "lightgbm_code": sha(Path(recall_n08_lightgbm.__file__)),
        "inputs": sha(root / "manifest.json"),
        "years": {},
    }
    for y in map(str, range(2021, 2026)):
        p = formula_root / y
        m = lightgbm_root / y / "lgb"
        formulas = recall_n14_genetic_programming.GeneticProgramming(formula_root, int(y))
        for file, digest in read(m / "manifest.json")["files"].items():
            check(sha(m / file) == digest, file)
        engine = recall_n08_lightgbm.LightGBMEngine(lightgbm_root, int(y), fields)
        ref = formulas.reference_day
        r = fetch("raw", ref[:7].replace("-", ""))
        keep = r["signal_date"].to_numpy() == ref
        errors = {}
        for arm, item in formulas.arms.items():
            if not item.get("tree"):
                continue
            a = recall_n14_genetic_programming.formula(
                item["tree"], {f: r[f].to_numpy()[keep].astype(float) for f in fields}
            )
            b = np.load(p / (arm + ".npy"), allow_pickle=False)
            errors[arm] = float(np.max(np.abs(a - b)))
            check(errors[arm] <= 1e-8 and np.array_equal(top(a), top(b)), arm)
        results = {
            "formula_errors": errors,
            "handoff": sha(p / "handoff.json"),
            "model": sha(m / "manifest.json"),
            "days": 0,
            "stocks": 0,
            "mutation_tests": 0,
            "nonempty": dict.fromkeys(routes, 0),
        }
        for month in range(1, 13):
            stamp = f"{y}{month:02}"
            r = fetch("raw", stamp)
            f = fetch("features", stamp)
            check(r.select([0, 1, 2]).equals(f.select([0, 1, 2])), stamp)
            dates = f["signal_date"].to_numpy()
            symbols = f["symbol"].to_numpy()
            z = np.column_stack([f[k].to_numpy() for k in fields])
            raw = np.column_stack([r[k].to_numpy() for k in fields]).astype(float)
            boundaries = np.r_[0, np.where(dates[1:] != dates[:-1])[0] + 1, len(dates)]

            def day_scores(engine, rank_matrix, values, s):
                d = dict(zip(fields, values[s].T))
                scores = {
                    "lgb": engine.predict(dates[s.start], rank_matrix[s]),
                    "vol_20": d["vol_20"],
                }
                scores.update(formulas.predict(dates[s.start], d))
                return scores

            for start, end in zip(boundaries, boundaries[1:]):
                sl = slice(start, end)
                day = dates[start]
                check((symbols[sl][1:] > symbols[sl][:-1]).all(), day)
                scores = day_scores(engine, z, raw, sl)
                if start == 0:
                    z2 = z.copy()
                    r2 = raw.copy()
                    z2[end:] = np.nan
                    r2[end:] = np.nan
                    replay = day_scores(engine, z2, r2, sl)
                    check(all(np.array_equal(scores[k], replay[k]) for k in routes), day)
                    results["mutation_tests"] += 1
                results["stocks"] += int(end - start)
                results["days"] += 1
                for name, score in scores.items():
                    check(np.isfinite(score).all(), day)
                    idx = top(score)
                    results["nonempty"][name] += int(len(idx) > 0)
                    lines = ["signal_date,symbol,score,rank"] + [
                        f"{day},{symbols[start + j]},{float(score[j]):.17g},{i}"
                        for i, j in enumerate(idx, 1)
                    ]
                    dest = out / name / (day + ".csv")
                    dest.write_bytes(("\n".join(lines) + "\n").encode())
        summary["years"][y] = results
        print(y, results, flush=True)
        del engine
    expected = {d + ".csv" for d in meta["days"] if "2021" <= d[:4] <= "2025"}
    for k in routes:
        folder = out / k
        files = {f.name: sha(f) for f in folder.glob("*.csv")}
        check(set(files) == expected, k)
        (folder / "manifest.json").write_text(json.dumps(files, indent=2))
    (out / "audit.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
