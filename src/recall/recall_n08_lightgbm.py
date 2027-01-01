"""N-08 LightGBM research inference on a single day's ranked features."""

import hashlib
import json
from pathlib import Path

import numpy as np


def leaf_probabilities(ids: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Reproduce binary LightGBM's double-precision, tree-ordered sum."""
    if ids.ndim != 2 or ids.dtype != np.int32 or not ids.shape[1]:
        raise ValueError("Invalid N-08 leaf matrix")
    if np.any(ids < 0) or np.any(ids >= len(values)):
        raise ValueError("Invalid N-08 leaf id")
    logits = np.add.accumulate(values[ids], axis=1, dtype=np.float64)[:, -1]
    return 1.0 / (1.0 + np.exp(-logits))


class LightGBMEngine:
    """Load the frozen TensorRT model for exactly one prediction year."""

    kind = "lgb"

    def __init__(self, root: Path, year: int, fields):
        import torch
        import tensorrt_bindings as trt

        folder = root / str(year) / self.kind
        manifest = json.loads((folder / "manifest.json").read_bytes())
        freeze = (root / "freeze.json").read_bytes()
        if (
            manifest["year"] != year
            or manifest["kind"] != self.kind
            or manifest["status"] != "research_only"
            or hashlib.sha256(freeze).hexdigest() != manifest["freeze"]
            or json.loads(freeze)["features"] != list(fields)
            or self.kind not in json.loads((root / "result.json").read_bytes())["passed_all_folds"]
        ):
            raise ValueError("N-08 model or feature contract mismatch")
        blob = (folder / "model.engine").read_bytes()
        if hashlib.sha256(blob).hexdigest() != manifest["files"]["model.engine"]:
            raise ValueError("N-08 engine fingerprint mismatch")
        self.year = year
        self.width = len(fields)
        self.torch = torch
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.model = self.runtime.deserialize_cuda_engine(blob)
        if self.model is None:
            raise RuntimeError("Cannot load N-08 TensorRT engine")
        self.leaves = None
        self.output = "score"
        self.columns = 1
        if self.kind == "lr":
            path = folder / "bias.npy"
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != manifest["files"].get(path.name):
                raise ValueError("N-08 logistic bias fingerprint mismatch")
            self.bias = np.load(path, allow_pickle=False)
            if self.bias.shape != (1,) or not np.isfinite(self.bias).all():
                raise ValueError("Invalid N-08 bias")
            self.output = "terms"
            self.columns = self.width * 53
        elif "leaf_values.npy" in manifest["files"]:
            path = folder / "leaf_values.npy"
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"][path.name]:
                raise ValueError("N-08 leaf fingerprint mismatch")
            self.leaves = np.load(path, allow_pickle=False)
            if (
                self.leaves.dtype != np.float64
                or self.leaves.ndim != 1
                or not np.isfinite(self.leaves).all()
            ):
                raise ValueError("Invalid N-08 leaf values")
            self.output = "leaf_ids"
            self.columns = self.model.get_tensor_shape(self.output)[1]
        expected = trt.int32 if self.leaves is not None else trt.float32
        if self.model.get_tensor_dtype(self.output) != expected or self.columns <= 0:
            raise ValueError("N-08 output contract mismatch")
        self.ctx = self.model.create_execution_context()
        if self.ctx is None:
            raise RuntimeError("Cannot create N-08 TensorRT execution context")

    def predict(self, day: str, ranks: np.ndarray) -> np.ndarray:
        """Score one trading day, preserving the input security order."""
        if not day.startswith(f"{self.year}-"):
            raise ValueError("N-08 prediction year mismatch")
        if ranks.ndim != 2 or ranks.shape[1] != self.width or not np.isfinite(ranks).all():
            raise ValueError("Invalid N-08 feature matrix")
        if not len(ranks):
            return np.empty(0, dtype=np.float64 if self.leaves is not None else np.float32)
        torch = self.torch
        inputs = torch.tensor(ranks, device="cuda", dtype=torch.float32).contiguous()
        dtype = torch.int32 if self.leaves is not None else torch.float32
        scores = torch.empty((len(ranks), self.columns), device="cuda", dtype=dtype)
        stream = torch.cuda.current_stream()
        if not (
            self.ctx.set_input_shape("X", tuple(inputs.shape))
            and tuple(self.ctx.get_tensor_shape(self.output)) == (len(ranks), self.columns)
            and self.ctx.set_tensor_address("X", inputs.data_ptr())
            and self.ctx.set_tensor_address(self.output, scores.data_ptr())
            and self.ctx.execute_async_v3(stream.cuda_stream)
        ):
            raise RuntimeError("N-08 TensorRT inference failed")
        stream.synchronize()
        raw = scores.cpu().numpy()
        if self.kind == "lr":
            logits = raw.sum(axis=1, dtype=np.float64) + self.bias[0]
            return 1.0 / (1.0 + np.exp(-logits))
        return raw.ravel() if self.leaves is None else leaf_probabilities(raw, self.leaves)


class LogisticControlEngine(LightGBMEngine):
    """Frozen linear benchmark on exactly the same daily ranks."""

    kind = "lr"


ROUTE = "n08_lightgbm"
VERSION = "1.1.0"
BATCHES = ("2016_2020", "2021_2025")
HISTORY_BATCH = "2000_2015"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_history_folds(dataset, source, freeze, fields, start, stop):
    """Verify the frozen training boundary without reading any label rows."""
    report = dataset / "train/report.json"
    if digest(report) != freeze["training"]:
        raise ValueError("Wrong N-08 training report")
    summary = json.loads(report.read_bytes())
    if summary["feature_manifest_sha256"] != digest(dataset / "manifest.json"):
        raise ValueError("Wrong N-08 history features")
    for year in range(start, stop + 1):
        model = source / str(year) / "lgb"
        meta = json.loads((model / "manifest.json").read_bytes())
        path = dataset / "train" / str(year) / "n08_manifest.json"
        fold = summary["folds"][str(year)]
        if (
            digest(path) != meta["training"]
            or meta["training"] != fold["manifests"]["n08"]["sha256"]
        ):
            raise ValueError(f"Wrong N-08 training fold {year}")
        spec = json.loads(path.read_bytes())
        cutoff = spec["train_cutoff"]
        months = [f"{y}{m:02}.parquet" for y in range(year - 5, year) for m in range(1, 13)]
        if (
            spec["prediction_year"] != year
            or spec["label_version"] != "v2"
            or spec["feature_columns"] != fields
            or cutoff[:4] != str(year - 1)
            or [item["path"] for item in spec["files"]] != months
            or any(item["max_maturity"] > cutoff for item in spec["files"])
            or not json.loads((model / "comparison.json").read_bytes())["passed"]
        ):
            raise ValueError(f"Invalid N-08 history contract {year}")


def install(root, inputs, batches, dataset, *, history=None):
    """Offline transfer only. Preserve Forge bytes and copy no training data."""
    import shutil

    if len(batches) != len(BATCHES):
        raise ValueError("Expected both original N-08 model batches")
    root.mkdir(parents=True, exist_ok=False)
    inputs.mkdir(parents=True, exist_ok=False)
    schema = root / "feature_schema.json"
    shutil.copyfile(dataset / schema.name, schema)
    fields = json.loads(schema.read_bytes())["fields"]
    release = dict(
        route=ROUTE,
        version=VERSION,
        status="published",
        features=fields,
        schema=digest(schema),
        years={},
        files={},
        inputs={},
        days=[],
    )
    # Older folds have their own five-year training manifest and PIT feature shards.
    sources = [(batch, source, dataset) for batch, source in zip(BATCHES, batches)]
    if history is not None:
        sources.insert(0, (HISTORY_BATCH, *history))
    for batch, source, dataset in sources:
        if digest(dataset / schema.name) != release["schema"]:
            raise ValueError("Incompatible N-08 history schema")
        data = json.loads((dataset / "manifest.json").read_bytes())
        target = root / batch
        target.mkdir()
        for name in ("freeze.json", "result.json"):
            shutil.copyfile(source / name, target / name)
        freeze = json.loads((target / "freeze.json").read_bytes())
        if freeze["schema"] != digest(schema) or freeze["features"] != fields or len(fields) != 10:
            raise ValueError("Wrong N-08 feature schema")
        start, stop = map(int, batch.split("_"))
        sessions = [d for d in data["days"] if start <= int(d[:4]) <= stop]
        if sessions != sorted(set(sessions)) or {int(d[:4]) for d in sessions} != set(
            range(start, stop + 1)
        ):
            raise ValueError("Incomplete or unordered N-08 prediction calendar")
        release["days"].extend(sessions)
        if batch == HISTORY_BATCH:
            _verify_history_folds(dataset, source, freeze, fields, start, stop)
        for year in range(start, stop + 1):
            sub = Path(str(year)) / "lgb"
            folder = target / sub
            folder.mkdir(parents=True)
            meta = json.loads((source / sub / "manifest.json").read_bytes())
            if meta["year"] != year or meta["freeze"] != digest(target / "freeze.json"):
                raise ValueError(f"Wrong N-08 fold {year}")
            for name in ("manifest.json", "model.engine", "leaf_values.npy", "comparison.json"):
                shutil.copyfile(source / sub / name, folder / name)
                if name != "manifest.json" and digest(folder / name) != meta["files"][name]:
                    raise ValueError(f"Damaged N-08 artifact {year}/{name}")
            release["years"][str(year)] = dict(
                batch=batch, training=meta["training"], dataset=freeze["training"]
            )
            for month in range(1, 13):
                name = f"{year}{month:02}.parquet"
                shutil.copyfile(dataset / "features" / name, inputs / name)
                expected = data["files"]["features/" + name]
                if digest(inputs / name) != expected:
                    raise ValueError(f"Damaged input {name}")
                release["inputs"][name] = expected
    release["files"] = {
        p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()
    }
    manifest = root / "release.json"
    manifest.write_bytes(json.dumps(release, indent=2, sort_keys=True).encode())
    print(digest(manifest))


def load_release(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("N-08 release fingerprint mismatch")
    meta = json.loads(raw)
    if (meta["route"], meta["version"], meta["status"]) != (ROUTE, VERSION, "published"):
        raise ValueError("Invalid N-08 release")
    for name, fingerprint in meta["files"].items():
        if digest(path.parent / name) != fingerprint:
            raise ValueError(f"N-08 artifact mismatch: {name}")
    schema = path.parent / "feature_schema.json"
    if (
        digest(schema) != meta["schema"]
        or json.loads(schema.read_bytes())["fields"] != meta["features"]
    ):
        raise ValueError("Invalid N-08 schema")
    return meta


def top_candidates(symbols, scores, limit=150):
    """按分数降序、代码升序截取独立候选，原 Top100 接口保留供历史核对。"""
    if limit < 1:
        raise ValueError("Invalid candidate limit")
    if (
        len(symbols) != len(scores)
        or not np.isfinite(scores).all()
        or len(set(symbols)) != len(symbols)
    ):
        raise ValueError("Invalid daily N-08 scores or duplicate symbols")
    return np.lexsort((symbols, -scores))[:limit]


def top100(symbols, scores):
    return top_candidates(symbols, scores, 100)


def replay(path, expected, inputs, output):
    """Build only this route, from an explicitly pinned local deployment."""
    import csv
    import os
    import sys
    import time
    import pyarrow.parquet as pq

    print(time.ctime(), os.getpid(), sys.argv, sys.path)
    meta = load_release(path, expected)
    output.mkdir(parents=True, exist_ok=False)
    days = iter(meta["days"])
    for year, fold in sorted(meta["years"].items()):
        engine = LightGBMEngine(path.parent / fold["batch"], int(year), meta["features"])
        for month in range(1, 13):
            file = inputs / f"{year}{month:02}.parquet"
            if digest(file) != meta["inputs"][file.name]:
                raise ValueError(f"Wrong N-08 input {file}")
            table = pq.read_table(file, columns=["signal_date", "symbol"] + meta["features"])
            dates = table["signal_date"].to_numpy()
            symbols = table["symbol"].to_numpy()
            x = np.column_stack([table[f].to_numpy() for f in meta["features"]])
            cuts = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1, len(dates)]
            for i, j in zip(cuts, cuts[1:]):
                day = dates[i]
                if day != next(days, None) or not day.startswith(f"{year}-{month:02}-"):
                    raise ValueError(f"Wrong N-08 session {day}")
                scores = engine.predict(day, x[i:j])
                order = top_candidates(symbols[i:j], scores)
                with (output / (day.replace("-", "") + ".csv")).open(
                    "w", encoding="utf-8-sig", newline=""
                ) as stream:
                    writer = csv.writer(stream)
                    writer.writerow(
                        "date symbol factor factor_status factor_version score rank side".split()
                    )
                    for rank, idx in enumerate(order, 1):
                        writer.writerow(
                            [
                                day,
                                symbols[i + idx],
                                ROUTE,
                                "published",
                                VERSION,
                                format(scores[idx], ".17g"),
                                rank,
                                "long",
                            ]
                        )
            print(time.ctime(), file.name, dates[-1], flush=True)
    if next(days, None) is not None:
        raise ValueError("Incomplete N-08 replay")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["install", "replay"])
    parser.add_argument("--root", type=Path, default=Path("output/models/recall") / ROUTE / VERSION)
    parser.add_argument("--inputs", type=Path, default=Path("output/inputs") / ROUTE / VERSION)
    parser.add_argument("--batches", type=Path, nargs=2)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--history", type=Path, nargs=2, metavar=("MODELS", "DATASET"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.action == "install":
        if not args.batches or not args.dataset:
            parser.error("install requires --batches and --dataset")
        install(args.root, args.inputs, args.batches, args.dataset, history=args.history)
    else:
        if not args.output or not args.sha256:
            parser.error("replay requires --output and --sha256")
        replay(args.root / "release.json", args.sha256, args.inputs, args.output)
