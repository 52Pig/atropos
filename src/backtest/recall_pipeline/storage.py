"""Atomic artifact writing and reproducibility metadata for research runs."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Union

from .. import __version__


SCHEMA_VERSION = 2


def evaluation_output_root(
    recall_dir: Path, dataset_root: Path, output_root: Optional[Path]
) -> Path:
    """Keep run-specific results outside the shared label store."""
    path = Path(output_root or recall_dir.parent / "evaluations").resolve()
    protected = next(
        (p for p in dataset_root.parents if p.name.lower() == "evaluation_datasets"),
        dataset_root,
    )
    if path.is_relative_to(protected):
        raise ValueError("Strategy evaluation output must be outside the shared label store")
    return path


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def read_git_provenance(repository_root: Union[str, Path]) -> dict[str, Any]:
    """Read the current commit and tracked-worktree state when Git metadata exists."""
    command = ["git", "-C", str(Path(repository_root).resolve())]
    try:
        commit = subprocess.run(
            [*command, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=3,
        ).stdout.strip()
        status = subprocess.run(
            [*command, "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=3,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "git_worktree_dirty": None}
    return {"git_commit": commit or None, "git_worktree_dirty": bool(status.strip())}


def fingerprint_csv_inputs(root: Union[str, Path]) -> str:
    """Fingerprint CSV inputs using relative path, byte length, and SHA-256."""
    return fingerprint(describe_csv_inputs(root))


def describe_csv_inputs(
    root: Union[str, Path], additional_files: Optional[Iterable[Union[str, Path]]] = None
) -> list[dict[str, Any]]:
    """Return content checksums for the daily CSV files in a data root."""
    input_root = Path(root).resolve()
    if not input_root.is_dir():
        raise FileNotFoundError(f"Market-data directory not found: {input_root}")
    records = []
    for path in sorted(input_root.glob("*.csv")):
        stat = path.stat()
        records.append(
            {
                "path": path.name,
                "size": stat.st_size,
                "sha256": sha256_file(path),
            }
        )
    for external_path in sorted(
        {Path(value).expanduser().resolve() for value in (additional_files or [])},
        key=lambda value: str(value).casefold(),
    ):
        if not external_path.is_file():
            raise FileNotFoundError(f"Configured pipeline input file not found: {external_path}")
        stat = external_path.stat()
        records.append(
            {
                "path": str(external_path),
                "size": stat.st_size,
                "sha256": sha256_file(external_path),
            }
        )
    if not records:
        raise ValueError(f"No CSV market data found under {input_root}")
    return records


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def write_json(path: Union[str, Path], value: Any) -> Path:
    output = Path(path)
    _atomic_text(output, json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")
    return output


def write_csv(
    path: Union[str, Path], fieldnames: list[str], rows: Iterable[Mapping[str, Any]]
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=str(output.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, output)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return output


class ArtifactManifest:
    """Tracks stage inputs and checksums of every output artifact."""

    def __init__(
        self,
        stage: str,
        run_id: str,
        stage_root: Union[str, Path],
        config_fingerprint: str,
        data_fingerprint: str,
        upstream_fingerprints: Optional[Mapping[str, str]] = None,
        code_fingerprint: Optional[str] = None,
        configuration: Optional[Mapping[str, Any]] = None,
        input_files: Optional[list[Mapping[str, Any]]] = None,
        git_commit: Optional[str] = None,
        git_worktree_dirty: Optional[bool] = None,
    ):
        self.stage = stage
        self.run_id = run_id
        self.root = Path(stage_root).resolve()
        self.config_fingerprint = config_fingerprint
        self.data_fingerprint = data_fingerprint
        self.upstream_fingerprints = dict(upstream_fingerprints or {})
        self.code_fingerprint = code_fingerprint
        self.configuration = dict(configuration or {})
        self.input_files = [dict(record) for record in (input_files or [])]
        self.git_commit = git_commit
        self.git_worktree_dirty = git_worktree_dirty
        self.outputs: dict[str, str] = {}

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def track(self, path: Union[str, Path]) -> None:
        artifact = Path(path).resolve()
        try:
            relative = artifact.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"Artifact must be inside stage directory: {artifact}") from exc
        if not artifact.is_file():
            raise FileNotFoundError(f"Cannot register missing artifact: {artifact}")
        self.outputs[relative.as_posix()] = sha256_file(artifact)

    def write(self) -> Path:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "stage": self.stage,
            "run_id": self.run_id,
            "status": "complete",
            "config_fingerprint": self.config_fingerprint,
            "configuration": self.configuration,
            "data_fingerprint": self.data_fingerprint,
            "input_files": self.input_files,
            "code_fingerprint": self.code_fingerprint,
            "git_commit": self.git_commit,
            "git_worktree_dirty": self.git_worktree_dirty,
            "upstream_fingerprints": self.upstream_fingerprints,
            "outputs": dict(sorted(self.outputs.items())),
            "software": {
                "atropos_version": __version__,
                "python_version": platform.python_version(),
            },
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        return write_json(self.manifest_path, payload)

    @staticmethod
    def verify(stage_root: Union[str, Path], expected_stage: Optional[str] = None) -> dict:
        root = Path(stage_root).resolve()
        path = root / "manifest.json"
        if not path.is_file():
            raise FileNotFoundError(f"Stage manifest not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "complete":
            raise ValueError(f"Stage is incomplete: {root}")
        if expected_stage is not None and payload.get("stage") != expected_stage:
            raise ValueError(f"Expected stage {expected_stage!r}, found {payload.get('stage')!r}")
        for relative, expected_hash in payload.get("outputs", {}).items():
            artifact = (root / relative).resolve()
            try:
                artifact.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"Manifest path escapes stage directory: {relative}") from exc
            if not artifact.is_file():
                raise FileNotFoundError(f"Manifest artifact is missing: {artifact}")
            if sha256_file(artifact) != expected_hash:
                raise ValueError(f"Artifact checksum mismatch: {artifact}")
        return payload
