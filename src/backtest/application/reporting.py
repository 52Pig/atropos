"""Persist common backtest artifacts at the application boundary."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping, Optional, Union

from .report import ReportGenerator
from ..config import BacktestConfig


def _json_default(value: Any) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


def write_result_json(path: Union[str, Path], payload: Mapping[str, Any]) -> str:
    """Write a UTF-8 result payload and return its path."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=_json_default)
    return str(output_path)


def write_run_artifacts(
    config: BacktestConfig,
    results: Mapping[str, Any],
    context: Any,
    *,
    result_filename: str = "results.json",
    report_filename: str = "report.html",
    result_payload: Optional[Mapping[str, Any]] = None,
    report_title: Optional[str] = None,
) -> str:
    """Write the standard JSON summary and optional HTML report."""
    if not config.generate_report:
        return ""

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "nav_series": [(d.isoformat(), value) for d, value in context.nav_series],
        "daily_returns": context.daily_returns,
        "trade_count": len(context.trade_log),
        "stop_reason": context.stop_reason,
        "stats": results.get("stats", {}),
        "run_metadata": context.run_metadata,
    }
    if result_payload:
        payload.update(result_payload)
    write_result_json(output_dir / result_filename, payload)

    report_path = output_dir / report_filename
    if config.generate_plots:
        title = report_title or f"Atropos Backtest: {config.start_date} to {config.end_date}"
        ReportGenerator(title=title).generate(results, str(report_path))
    return str(report_path)
