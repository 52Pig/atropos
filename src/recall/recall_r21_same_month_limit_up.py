"""Published adapter for frozen R-21 same-month limit-up candidates."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import date
from pathlib import Path

from .base import Factor


ROUTE_NAME = "r21_other_months_excluding_same_month"
ROUTE_VERSION = "0.4.0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class R21SameMonthLimitUp(Factor):
    """Consume the published R21-D list produced by the label-free shadow job."""

    def __init__(self, candidate_runs_roots: list[str], name: str = ROUTE_NAME):
        super().__init__(name)
        if not candidate_runs_roots:
            raise ValueError("R-21 requires at least one candidate run root")
        self.candidate_runs_roots = tuple(Path(root).resolve() for root in candidate_runs_roots)

    def compute(self, universe, date: date, data_source) -> dict[str, float]:
        day_key = date.strftime("%Y%m%d")
        run_dirs = []
        for root in self.candidate_runs_roots:
            if (root / "recall" / "manifest.json").is_file():
                run_dirs.append(root)
            else:
                run_dirs.extend(path for path in root.glob(f"{day_key}_*") if path.is_dir())
        run_dirs.sort(key=lambda path: path.as_posix(), reverse=True)
        for run_dir in run_dirs:
            recall_root = run_dir / "recall"
            manifest_path = recall_root / "manifest.json"
            holdings_path = recall_root / "holdings" / ROUTE_NAME / f"{day_key}.csv"
            if not manifest_path.is_file() or not holdings_path.is_file():
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                manifest.get("status") != "complete"
                or manifest.get("route_version") != ROUTE_VERSION
            ):
                continue
            relative = holdings_path.relative_to(recall_root).as_posix()
            expected = manifest.get("outputs", {}).get(relative)
            if not expected or _sha256(holdings_path) != expected:
                raise ValueError(f"R-21 candidate checksum mismatch: {holdings_path}")
            scores = {}
            with holdings_path.open("r", encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    if row.get("date") != date.isoformat() or row.get("side") != "long":
                        raise ValueError(f"Invalid R-21 candidate row in {holdings_path}")
                    symbol = row["symbol"]
                    if symbol in universe:
                        scores[symbol] = float(row["score"])
            return scores
        raise FileNotFoundError(
            f"No complete R-21 v{ROUTE_VERSION} candidate artifact for {date} "
            f"under {self.candidate_runs_roots}"
        )


def create_factor(params: dict, name: str) -> Factor:
    return R21SameMonthLimitUp(name=name, **params)
