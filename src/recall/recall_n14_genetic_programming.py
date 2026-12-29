"""N-14 frozen genetic programming inference on one daily cross-section."""

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np


def formula(t, fields):
    if len(t) == 1:
        return fields[t[0]]
    op = t[0]
    x = formula(t[1], fields)
    if op == "rank":
        a = np.sort(x)
        return (np.searchsorted(a, x) + np.searchsorted(a, x, "right") + 1) / (2 * len(x))
    if op == "neg":
        return -x
    if op == "abs":
        return abs(x)
    return {
        "max": np.maximum,
        "min": np.minimum,
        "mul": np.multiply,
        "add": np.add,
        "sub": np.subtract,
    }[op](x, formula(t[2], fields))


class GeneticProgramming:
    """Load the selected trees without reading labels or fitting on prediction data."""

    def __init__(self, root: Path, year: int):
        folder = root / str(year)
        report = json.loads((folder / "handoff.json").read_bytes())
        freeze = (root / "freeze.json").read_bytes()
        if (
            report["year"] != year
            or json.loads(freeze)["status"] != "research_only"
            or hashlib.sha256(freeze).hexdigest() != report["freeze"]
        ):
            raise ValueError("N-14 year or freeze mismatch")
        for key, name in [("selection", "selected.json"), ("attempts", "attempts.jsonl")]:
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != report[key]:
                raise ValueError(f"N-14 fingerprint mismatch: {name}")
        chosen = json.loads((folder / "selected.json").read_bytes())
        self.year = year
        self.reference_day = report["reference_day"]
        self.arms = {}
        for key, item in report["arms"].items():
            # Preserve the original signed-off research files under their historical keys.
            name = "genetic_programming" if key == "gp" else key
            if name in self.arms or item.get("tree") != (chosen[key] or {}).get("tree"):
                raise ValueError("N-14 selected formula mismatch")
            if item["passed"] and not item.get("tree"):
                raise ValueError("Missing N-14 formula")
            self.arms[name] = item
        if set(self.arms) != {"genetic_programming", "random"}:
            raise ValueError("Unexpected N-14 arms")

    def predict(self, day: str, fields: dict) -> dict:
        if date.fromisoformat(day).year != self.year:
            raise ValueError("N-14 prediction year mismatch")
        values = {name: np.asarray(x, dtype=np.float64) for name, x in fields.items()}
        if len({x.shape for x in values.values()}) != 1 or any(
            x.ndim != 1 or not np.isfinite(x).all() for x in values.values()
        ):
            raise ValueError("Invalid daily feature cross-section")
        return {
            name: formula(item["tree"], values) if item["passed"] else np.empty(0)
            for name, item in self.arms.items()
        }
