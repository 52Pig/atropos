"""Local paths for standalone ranking runs, independent of the joint pipeline."""

import re
from pathlib import Path, PureWindowsPath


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
