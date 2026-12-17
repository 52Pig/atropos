"""Stream PIT minute partitions, audit sell-pressure gates, and evaluate candidates."""

from __future__ import annotations

import argparse
import bisect
import gzip
import hashlib
import html
import json
import logging
import math
import time
import uuid
from collections import Counter, deque
from datetime import date, datetime, timezone
from pathlib import Path

try:
    import orjson
except ImportError:  # pragma: no cover - the project environment includes orjson
    orjson = None

from execution.market_rules import price_limit_ratio
from recall.recall_sell_pressure import (
    DEFAULT_MIN_VALID_Q_RETURNS,
    build_day_metrics,
    compute_stages,
    historical_baselines,
)

from .label_evaluation import evaluate_outputs
from .storage import ArtifactManifest, fingerprint, read_git_provenance, write_csv, write_json

logger = logging.getLogger(__name__)
PIT_PATTERN = "hs_quant_base_*.json"
HOLDING_FIELDS = [
    "date",
    "symbol",
    "factor",
    "factor_status",
    "factor_version",
    "score",
    "rank",
    "side",
]
GATE_FIELDS = [
    "signal_date",
    "route",
    "gate",
    "universe_count",
    "valid_score_count",
    "universe_coverage",
    "expected_candidates_at_20pct",
    "candidates_at_100_cap",
    "fills_100_slots",
]
Q_COUNT_FIELDS = ["signal_date", "route_window", "valid_return_count", "stock_days"]
MINIMUM_CROSS_SECTION = 30


def _json_loads(line: bytes):
    return orjson.loads(line) if orjson else json.loads(line)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _partition_date(path: Path) -> date:
    return date.fromisoformat(f"{path.stem[-8:-4]}-{path.stem[-4:-2]}-{path.stem[-2:]}")


def _partitions(input_root: Path) -> list[Path]:
    paths = sorted(
        path
        for year in input_root.iterdir()
        if year.is_dir() and year.name.isdigit()
        for path in year.glob(PIT_PATTERN)
    )
    dates = [_partition_date(path) for path in paths]
    if not paths or dates != sorted(set(dates)):
        raise ValueError("PIT partitions must exist and have unique, sorted trade dates")
    return paths


def _reference_inputs(root: Path) -> tuple[dict[str, date], dict[tuple[str, str], int], list[dict]]:
    listing_dates: dict[str, date] = {}
    limits: dict[tuple[str, str], int] = {}
    records = []
    stock_root = root / "stock_basic"
    if not stock_root.is_dir():
        raise FileNotFoundError(f"Missing Tushare stock_basic reference cache: {stock_root}")
    for path in sorted(stock_root.glob("*.json.gz")):
        records.append(
            {"path": str(path.resolve()), "size": path.stat().st_size, "sha256": _sha256(path)}
        )
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            payload = json.load(stream)
        data = payload["response"]["data"]
        for values in data["items"]:
            row = dict(zip(data["fields"], values))
            code = str(row.get("symbol") or str(row.get("ts_code", ""))[:6])
            listed = row.get("list_date")
            if code and listed:
                listed_day = date.fromisoformat(f"{listed[:4]}-{listed[4:6]}-{listed[6:8]}")
                previous = listing_dates.setdefault(code, listed_day)
                if previous != listed_day:
                    raise ValueError(f"Conflicting listing dates for {code}")

    limit_root = root / "stk_limit"
    if limit_root.is_dir():
        for path in sorted(limit_root.glob("*.json.gz")):
            records.append(
                {"path": str(path.resolve()), "size": path.stat().st_size, "sha256": _sha256(path)}
            )
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                payload = json.load(stream)
            data = payload["response"]["data"]
            for values in data["items"]:
                row = dict(zip(data["fields"], values))
                if not row.get("down_limit"):
                    continue
                key = (str(row["ts_code"])[:6], str(row["trade_date"]))
                cents = round(float(row["down_limit"]) * 100)
                old = limits.setdefault(key, cents)
                if old != cents:
                    raise ValueError(f"Conflicting limit prices for {key}")
    return listing_dates, limits, records


def _limit_down_cents(
    symbol: str,
    trade_day: date,
    name: str,
    prior_close_raw: float | None,
    listing_age: int,
    exact_limits: dict[tuple[str, str], int],
) -> tuple[float | None, str]:
    exact = exact_limits.get((symbol, trade_day.strftime("%Y%m%d")))
    if exact is not None:
        return exact / 100.0, "tushare_stk_limit"
    if listing_age < 5 or prior_close_raw is None or not math.isfinite(prior_close_raw):
        return None, "unknown"
    if prior_close_raw <= 0:
        return None, "unknown"
    is_st = _has_st_prefix(name)
    rate = round(price_limit_ratio(symbol, trade_day, is_st) * 100)
    reference_cents = round(prior_close_raw * 100)
    if is_st and rate == 10:
        rate = 5
    lower = max(1, min(reference_cents - 1, (reference_cents * (100 - rate) + 50) // 100))
    return lower / 100.0, "rule_derived_from_t_minus_1_close"


def _has_st_prefix(name: str) -> bool:
    return name.strip().upper().startswith(("ST", "*ST"))


def _stock_age(
    symbol: str,
    trade_index: int,
    sessions: list[date],
    listing_dates: dict[str, date],
) -> int | None:
    listed = listing_dates.get(symbol)
    if listed is None:
        return None
    first_session = bisect.bisect_left(sessions, listed)
    if first_session >= len(sessions):
        return None
    return trade_index - first_session


def _raw_minute_rows(rows: list[list], weight: float):
    inverse_weight = 1.0 / weight
    for row in rows:
        yield [
            row[0],
            *(float(value) * inverse_weight for value in row[1:5]),
            float(row[5]),
            float(row[6]),
        ]


def _eligible_stock(symbol: str, info: dict, post_close: dict, age: int | None) -> tuple[bool, str]:
    if symbol == "000300":
        return False, "benchmark"
    if age is None:
        return False, "listing_date_missing"
    if age < 20:
        return False, "listing_age_under_20_sessions"
    if info.get("historical_name_status") != "available":
        return False, "historical_name_unavailable"
    name_date = info.get("name_as_of_date")
    if not name_date or name_date > info.get("trade_date", ""):
        return False, "name_timestamp_after_signal"
    name = str(info.get("name") or "")
    if _has_st_prefix(name):
        return False, "st_security"
    volume = post_close.get("daily_volume")
    if volume is None or float(volume) <= 0:
        return False, "suspended_or_zero_volume"
    return True, "eligible"


def _write_holding(
    path: Path, trade_day: date, name: str, version: str, scores: list[tuple[str, float]]
) -> None:
    rows = [
        {
            "date": trade_day.isoformat(),
            "symbol": symbol,
            "factor": name,
            "factor_status": "exploratory",
            "factor_version": version,
            "score": f"{score:.12g}",
            "rank": rank,
            "side": "long",
        }
        for rank, (symbol, score) in enumerate(scores, start=1)
    ]
    write_csv(path, HOLDING_FIELDS, rows)


def _top_candidates(scores: dict[str, float]) -> list[tuple[str, float]]:
    if len(scores) < MINIMUM_CROSS_SECTION:
        return []
    count = min(len(scores), math.floor(len(scores) * 0.2), 100)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:count]


def _top_fixed_budget(scores: dict[str, float], budget: int = 100) -> list[tuple[str, float]]:
    if len(scores) < MINIMUM_CROSS_SECTION:
        return []
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:budget]


def _report_html(summary_rows: list[dict], run_id: str) -> str:
    summary_fields = [
        "route",
        "gate",
        "days",
        "mean_valid_scores",
        "median_valid_scores",
        "mean_coverage",
        "days_with_500_scores",
        "days_filling_100_candidates",
        "mean_candidates_at_cap",
    ]
    table = "".join(
        "<tr>"
        + "".join(f"<td>{html.escape(str(row[key]))}</td>" for key in summary_fields)
        + "</tr>"
        for row in summary_rows
    )
    headers = "".join(f"<th>{html.escape(key)}</th>" for key in summary_fields)
    return f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>抛压策略覆盖率审计</title>
<style>body{{font:14px/1.5 Segoe UI,Microsoft YaHei,sans-serif;margin:30px;color:#202a32}}main{{max-width:1500px;margin:auto}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{padding:8px;border-bottom:1px solid #dce2e6;text-align:right}}th{{background:#edf2f4;position:sticky;top:0}}h1{{font-size:22px}}p{{color:#52616b}}</style>
<main><h1>抛压召回覆盖率审计</h1><p>运行 {html.escape(run_id)} · 本表只统计信号日可用输入，不读取未来收益标签。</p>
<table><thead><tr>{headers}</tr></thead><tbody>{table}</tbody></table></main></html>"""


def _summarize_coverage(daily_rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in daily_rows:
        groups.setdefault((row["route"], row["gate"]), []).append(row)
    result = []
    for (route, gate), rows in sorted(groups.items()):
        valid = [int(row["valid_score_count"]) for row in rows]
        caps = [int(row["candidates_at_100_cap"]) for row in rows]
        result.append(
            {
                "route": route,
                "gate": gate,
                "days": len(rows),
                "mean_valid_scores": f"{sum(valid) / len(valid):.2f}" if valid else "0",
                "median_valid_scores": sorted(valid)[len(valid) // 2] if valid else 0,
                "mean_coverage": f"{sum(float(row['universe_coverage']) for row in rows) / len(rows):.6f}"
                if rows
                else "0",
                "days_with_500_scores": sum(value >= 500 for value in valid),
                "days_filling_100_candidates": sum(int(row["fills_100_slots"]) for row in rows),
                "mean_candidates_at_cap": f"{sum(caps) / len(caps):.2f}" if caps else "0",
            }
        )
    return result


def run_research(
    input_root: Path,
    references_root: Path,
    dataset_root: Path,
    output_root: Path,
    start: date,
    end: date,
    minimum_q_returns: int = DEFAULT_MIN_VALID_Q_RETURNS,
    timeout_seconds: float = 7200,
) -> Path:
    if end < start or timeout_seconds <= 0:
        raise ValueError("Date range and timeout must be positive and ordered")
    if not 1 <= minimum_q_returns <= 54:
        raise ValueError("minimum_q_returns must be in [1, 54]")
    if not (dataset_root / "manifest.json").is_file():
        raise FileNotFoundError(f"Missing fixed evaluation dataset: {dataset_root}")

    input_root, references_root, dataset_root = map(
        Path.resolve, (input_root, references_root, dataset_root)
    )
    all_paths = _partitions(input_root)
    all_dates = [_partition_date(path) for path in all_paths]
    signal_indices = [i for i, day in enumerate(all_dates) if start <= day <= end]
    if not signal_indices:
        raise FileNotFoundError("No PIT source partitions overlap the requested dates")
    first_index, last_index = signal_indices[0], signal_indices[-1]
    if first_index < 20:
        raise ValueError("At least 20 prior PIT trading sessions are required for warm-up")
    work_paths = all_paths[first_index - 20 : last_index + 1]
    work_dates = all_dates[first_index - 20 : last_index + 1]

    listing_dates, exact_limits, reference_records = _reference_inputs(references_root)
    config = {
        "input_root": str(input_root),
        "references_root": str(references_root),
        "dataset_root": str(dataset_root),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "minimum_q_returns": minimum_q_returns,
        "history_sessions": 20,
        "minimum_history_observations": 15,
        "candidate_fraction": 0.2,
        "candidate_cap": 100,
        "minimum_cross_section": MINIMUM_CROSS_SECTION,
        "universe": "listed 20 sessions, non-ST, positive daily volume, excluding 000300",
        "limit_rule": "Tushare daily limit where available, otherwise dated execution.market_rules using T-1 raw close and T-day name status",
    }
    code_records = {
        "research": _sha256(Path(__file__).resolve()),
        "strategy": _sha256(
            Path(__file__).resolve().parents[2] / "recall" / "recall_sell_pressure.py"
        ),
    }
    run_id = (
        f"sell_pressure_{start:%Y%m%d}_{end:%Y%m%d}_"
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{fingerprint([config, code_records])[:8]}"
    )
    final_root = output_root.resolve() / run_id
    if final_root.exists():
        raise FileExistsError(f"Research run already exists: {final_root}")
    building_root = final_root.with_name(f"{final_root.name}.building-{uuid.uuid4().hex[:8]}")
    recall_root = building_root / "recall"
    recall_root.mkdir(parents=True)

    deadline = time.monotonic() + timeout_seconds
    history: dict[str, deque] = {}
    daily_gates = []
    q_histograms: Counter = Counter()
    quality_reasons: Counter = Counter()
    source_records = []
    decay_main_name = "sell_pressure_decay"
    decay_alt_name = "sell_pressure_decay_g11"
    absorption_main_name = "sell_pressure_absorption"
    absorption_alt_name = "sell_pressure_absorption_g11"
    experiment_scores: dict[str, dict[str, float]] = {}
    total_bytes = 0
    started = time.monotonic()

    try:
        for partition_number, (path, trade_day) in enumerate(zip(work_paths, work_dates), start=1):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"PIT research exceeded {timeout_seconds} seconds")
            digest = hashlib.sha256()
            today_symbols = set()
            day_scores = {
                decay_main_name: {},
                decay_alt_name: {},
                absorption_main_name: {},
                absorption_alt_name: {},
            }
            experiment_scores = {}
            day_counts = Counter()
            day_gate_scores: dict[tuple[str, str], dict[str, float]] = {}
            day_reasons = Counter()
            trade_index = partition_number - 1

            with path.open("rb") as stream:
                for line in stream:
                    digest.update(line)
                    total_bytes += len(line)
                    if not line.strip():
                        continue
                    stocks = _json_loads(line)
                    if not isinstance(stocks, dict):
                        raise ValueError(f"Expected an object per PIT JSONL line: {path}")
                    for symbol, record in stocks.items():
                        if len(symbol) != 6 or not symbol.isdigit():
                            continue
                        today_symbols.add(symbol)
                        info = record.get("i", {})
                        if info.get("trade_date") != trade_day.strftime("%Y%m%d"):
                            raise ValueError(
                                f"PIT stock date differs from partition: {path} {symbol}"
                            )
                        if (
                            info.get("feature_frequency") != "daily"
                            or info.get("feature_cutoff") != "after_close"
                        ):
                            raise ValueError(f"Unexpected PIT feature timing: {path} {symbol}")
                        if (
                            info.get("front_adjusted") is not False
                            or info.get("adjustment_basis_uses_future_actions") is not False
                        ):
                            raise ValueError(f"Uncertified adjustment basis: {path} {symbol}")
                        weight = float(info.get("adjustment_weight") or 0)
                        if not math.isfinite(weight) or weight <= 0:
                            raise ValueError(f"Invalid dated adjustment weight: {path} {symbol}")

                        post_close = info.get("post_close", {})
                        age = _stock_age(symbol, trade_index, work_dates, listing_dates)
                        eligible, reason = _eligible_stock(symbol, info, post_close, age)
                        day_reasons[reason] += 1
                        if eligible:
                            day_counts["universe"] += 1

                        name = str(info.get("name") or record.get("name") or "")
                        previous_close = post_close.get("pre_close")
                        previous_close_raw = (
                            float(previous_close) / weight if previous_close is not None else None
                        )
                        lower_limit, limit_source = _limit_down_cents(
                            symbol,
                            trade_day,
                            name,
                            previous_close_raw,
                            age if age is not None else -1,
                            exact_limits,
                        )
                        if limit_source == "unknown":
                            day_reasons["limit_price_unknown"] += 1
                        else:
                            day_counts[f"limit_source:{limit_source}"] += 1

                        minute_rows = record.get("d") or []
                        metrics = build_day_metrics(
                            _raw_minute_rows(minute_rows, weight),
                            official_high=float(post_close.get("bar_high") or math.nan) / weight,
                            official_low=float(post_close.get("bar_low") or math.nan) / weight,
                            official_close=float(post_close.get("bar_close") or math.nan) / weight,
                            lower_limit=lower_limit,
                            minimum_q_returns=minimum_q_returns,
                        )
                        if start <= trade_day <= end and metrics.early.complete:
                            q_histograms[("early", metrics.early.valid_returns)] += 1
                        if start <= trade_day <= end and metrics.tail.complete:
                            q_histograms[("tail", metrics.tail.valid_returns)] += 1
                        if not metrics.early.complete:
                            day_reasons["early_window_incomplete"] += 1
                        if not metrics.tail.complete:
                            day_reasons["tail_window_incomplete"] += 1
                        if not metrics.mid_complete:
                            day_reasons["mid_window_incomplete"] += 1

                        stock_history = history.setdefault(symbol, deque(maxlen=20))
                        baselines = (
                            historical_baselines(list(stock_history))
                            if len(stock_history) == 20
                            else None
                        )
                        if len(stock_history) == 20 and baselines is None:
                            day_reasons["history_baseline_unavailable"] += 1
                        result = compute_stages(metrics, baselines, eligible)
                        stages = result["stages"]
                        for gate, state in stages.items():
                            if gate.startswith("decay_"):
                                route = "sell_pressure_decay"
                            elif gate.startswith("absorption_"):
                                route = "sell_pressure_absorption"
                            else:
                                route = "shared"
                            if route == "shared":
                                routes = ("sell_pressure_decay", "sell_pressure_absorption")
                            else:
                                routes = (route,)
                            if start <= trade_day <= end and state["eligible"]:
                                score = state["score"]
                                if score is not None and math.isfinite(float(score)):
                                    for route_name in routes:
                                        day_gate_scores.setdefault((route_name, gate), {})[
                                            symbol
                                        ] = float(score)
                                    if gate.startswith("G") and gate[1:].isdigit():
                                        experiment_scores.setdefault(f"sell_pressure_{gate}", {})[
                                            symbol
                                        ] = float(score)
                                    elif gate.startswith("decay_"):
                                        experiment_scores.setdefault(
                                            f"sell_pressure_decay_{gate[6:]}", {}
                                        )[symbol] = float(score)
                                    elif gate.startswith("absorption_"):
                                        experiment_scores.setdefault(
                                            f"sell_pressure_absorption_{gate[11:]}", {}
                                        )[symbol] = float(score)

                        if eligible:
                            for route, gate, factor_name in (
                                ("sell_pressure_decay", "decay_G10", decay_main_name),
                                ("sell_pressure_decay", "decay_G11", decay_alt_name),
                                ("sell_pressure_absorption", "absorption_G9", absorption_main_name),
                                ("sell_pressure_absorption", "absorption_G11", absorption_alt_name),
                            ):
                                state = stages[gate]
                                if state["eligible"] and state["score"] is not None:
                                    day_scores[factor_name][symbol] = float(state["score"])

                        stock_history.append(
                            {
                                "q_early": metrics.early.q,
                                "q_tail": metrics.tail.q,
                                "amount_early": metrics.early.amount
                                if metrics.early.complete
                                else None,
                                "amount_tail": metrics.tail.amount
                                if metrics.tail.complete
                                else None,
                            }
                        )

            for symbol, stock_history in history.items():
                if symbol not in today_symbols:
                    stock_history.append(
                        {"q_early": None, "q_tail": None, "amount_early": None, "amount_tail": None}
                    )

            if start <= trade_day <= end:
                expected_gates = {
                    "sell_pressure_decay": [
                        *(f"G{i}" for i in range(9)),
                        *(f"decay_G{i}" for i in range(9, 12)),
                    ],
                    "sell_pressure_absorption": [
                        *(f"G{i}" for i in range(9)),
                        "absorption_G9",
                        "absorption_G10_V_lt_1",
                        "absorption_G10_V_ge_1",
                        "absorption_G11",
                    ],
                }
                for route, gates in expected_gates.items():
                    for gate in gates:
                        scores = day_gate_scores.get((route, gate), {})
                        score_count = len(scores)
                        candidates = (
                            min(score_count, math.floor(score_count * 0.2), 100)
                            if score_count >= MINIMUM_CROSS_SECTION
                            else 0
                        )
                        daily_gates.append(
                            {
                                "signal_date": trade_day.isoformat(),
                                "route": route,
                                "gate": gate,
                                "universe_count": int(day_counts["universe"]),
                                "valid_score_count": score_count,
                                "universe_coverage": f"{score_count / day_counts['universe']:.8f}"
                                if day_counts["universe"]
                                else "0",
                                "expected_candidates_at_20pct": candidates,
                                "candidates_at_100_cap": candidates,
                                "fills_100_slots": int(score_count >= 500),
                            }
                        )

                for factor_name, scores in day_scores.items():
                    _write_holding(
                        recall_root / "holdings" / factor_name / f"{trade_day:%Y%m%d}.csv",
                        trade_day,
                        factor_name,
                        {
                            decay_main_name: "0.6.0",
                            decay_alt_name: "0.6.0-g11",
                            absorption_main_name: "0.4.0",
                            absorption_alt_name: "0.4.0-g11",
                        }[factor_name],
                        _top_candidates(scores),
                    )
                experiment_root = recall_root / "candidate_experiments" / "gate_top100"
                for factor_name, scores in experiment_scores.items():
                    _write_holding(
                        experiment_root / "holdings" / factor_name / f"{trade_day:%Y%m%d}.csv",
                        trade_day,
                        factor_name,
                        "1.0.0",
                        _top_fixed_budget(scores),
                    )
                for reason, count in day_reasons.items():
                    quality_reasons[(trade_day.isoformat(), reason)] += count

            source_records.append(
                {
                    "path": str(path.resolve()),
                    "size": path.stat().st_size,
                    "sha256": digest.hexdigest(),
                }
            )
            if (
                partition_number == 1
                or partition_number % 25 == 0
                or partition_number == len(work_paths)
            ):
                elapsed = time.monotonic() - started
                message = (
                    f"processed {partition_number}/{len(work_paths)} partitions through {trade_day}, "
                    f"read_gib={total_bytes / (1024**3):.2f}, elapsed_seconds={elapsed:.0f}"
                )
                logger.info(message)
                print(message, flush=True)

        # Summaries use the per-signal-day denominator and contain no future labels.
        coverage_summary = _summarize_coverage(daily_gates)
        daily_rows = [row for row in daily_gates if "valid_score_count" in row]
        write_csv(recall_root / "gate_coverage_daily.csv", GATE_FIELDS, daily_rows)
        summary_fields = [
            "route",
            "gate",
            "days",
            "mean_valid_scores",
            "median_valid_scores",
            "mean_coverage",
            "days_with_500_scores",
            "days_filling_100_candidates",
            "mean_candidates_at_cap",
        ]
        write_csv(recall_root / "gate_coverage_summary.csv", summary_fields, coverage_summary)
        histogram_rows = [
            {"route_window": window, "valid_return_count": count, "stock_days": number}
            for (window, count), number in sorted(q_histograms.items())
        ]
        write_csv(recall_root / "q_valid_return_histogram.csv", Q_COUNT_FIELDS[1:], histogram_rows)
        reason_rows = [
            {"signal_date": day, "reason": reason, "stock_days": count}
            for (day, reason), count in sorted(quality_reasons.items())
        ]
        write_csv(
            recall_root / "data_quality_rejections.csv",
            ["signal_date", "reason", "stock_days"],
            reason_rows,
        )
        report_path = recall_root / "coverage_report.html"
        report_path.write_text(_report_html(coverage_summary, run_id), encoding="utf-8")
        factor_versions = {
            decay_main_name: "0.6.0",
            decay_alt_name: "0.6.0-g11",
            absorption_main_name: "0.4.0",
            absorption_alt_name: "0.4.0-g11",
        }
        factor_catalog = [
            {
                "name": name,
                "version": factor_versions[name],
                "status": "exploratory",
                "backtests": {},
            }
            for name in factor_versions
        ]
        write_json(recall_root / "factor_catalog.json", factor_catalog)
        write_json(
            recall_root / "research_definition.json",
            {
                "schema_version": 1,
                "strategy_versions": {
                    "sell_pressure_decay": "0.6.0",
                    "sell_pressure_absorption": "0.4.0",
                },
                "gate_definitions": "docs/recall/sell_pressure_decay.md#9-固定评价和单变量消融",
                "score_outputs": {
                    decay_main_name: "decay G10 eligibility, D score",
                    decay_alt_name: "decay G11 eligibility, D * max(-ln(A_tail), 0) score",
                    absorption_main_name: "absorption G9 eligibility, D score",
                    absorption_alt_name: "absorption G11 eligibility, D * ln(A_tail) score",
                },
                "q_observation_histogram": "q_valid_return_histogram.csv",
                "minimum_q_valid_returns": minimum_q_returns,
                "minimum_cross_section": MINIMUM_CROSS_SECTION,
                "candidate_experiments": {
                    "root": "candidate_experiments/gate_top100/holdings",
                    "candidate_budget": 100,
                    "selection_rule": "top 100 eligible scores, score descending then symbol ascending; empty below 30 valid scores",
                    "variants": "G0-G8 with both E and L hard gates absent until their listed stage, decay G9/G10/G11, absorption G9/G10_V_lt_1/G10_V_ge_1/G11",
                    "continuous_e_l_experiment": "G2 ranked by D=1-L/E without E>=1.5 or L<1 hard gates; D is monotonic in E/L",
                    "future_labels_used_for_candidates": False,
                },
                "future_data_policy": "The daily loop scores a date using only that date's PIT rows and the prior 20 sessions; later partitions are never passed into the score function.",
            },
        )

        provenance = read_git_provenance(Path(__file__).resolve().parents[3])
        data_fingerprint = fingerprint(source_records + reference_records)
        manifest = ArtifactManifest(
            stage="stage1",
            run_id=run_id,
            stage_root=recall_root,
            config_fingerprint=fingerprint(config),
            data_fingerprint=data_fingerprint,
            code_fingerprint=fingerprint(
                {"modules": code_records, "version": "sell_pressure_research_v1"}
            ),
            configuration=config,
            input_files=source_records + reference_records,
            git_commit=provenance.get("git_commit"),
            git_worktree_dirty=provenance.get("git_worktree_dirty"),
        )
        for artifact in sorted(recall_root.rglob("*")):
            if artifact.is_file() and artifact.name != "manifest.json":
                manifest.track(artifact)
        manifest.write()
        building_root.rename(final_root)
        evaluation_root = evaluate_outputs(
            final_root / "recall",
            dataset_root,
            recall_top_n=100,
            output_root=final_root / "evaluations",
        )
        write_json(
            final_root / "run_summary.json",
            {
                "run_id": run_id,
                "recall_root": str(final_root / "recall"),
                "coverage_report": str(final_root / "recall" / "coverage_report.html"),
                "label_evaluation": str(evaluation_root),
                "input_bytes_read": total_bytes,
                "input_partitions": len(source_records),
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "minimum_q_valid_returns": minimum_q_returns,
            },
        )
        return final_root
    except BaseException:
        if building_root.exists():
            failure = building_root / "FAILED.json"
            write_json(
                failure,
                {
                    "run_id": run_id,
                    "status": "failed",
                    "last_completed_partitions": len(source_records),
                },
            )
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True, help="PIT minute JSONL root")
    parser.add_argument(
        "--references", type=Path, required=True, help="Read-only Tushare reference cache"
    )
    parser.add_argument(
        "--dataset-root", type=Path, required=True, help="Shared recall_rank_targets/v2 directory"
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("output/recall_pipeline/sell_pressure/runs")
    )
    parser.add_argument("--start", type=date.fromisoformat, default=date(2021, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025, 12, 31))
    parser.add_argument("--min-valid-q-returns", type=int, default=DEFAULT_MIN_VALID_Q_RETURNS)
    parser.add_argument("--timeout-seconds", type=float, default=7200)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = run_research(
        args.input_root,
        args.references,
        args.dataset_root,
        args.output_root,
        args.start,
        args.end,
        minimum_q_returns=args.min_valid_q_returns,
        timeout_seconds=args.timeout_seconds,
    )
    print(f"Research complete: {result}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
