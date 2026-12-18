"""Run the label-free R-18 A2 stability and information audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from collections import deque
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from .sell_pressure_research import _eligible_stock, _reference_inputs, _stock_age

try:
    import orjson
except ImportError:  # pragma: no cover
    orjson = None


SESSIONS = (("09:31", "11:30"), ("13:01", "14:56"))
HISTORY_DAYS = 20
MIN_HISTORY = 18
MIN_OBSERVATIONS = 180
VAR_FLOOR = 1e-8


def _loads(data: bytes):
    return orjson.loads(data) if orjson else json.loads(data)


def _partition_date(path: Path) -> date:
    value = path.stem[-8:]
    return date.fromisoformat(f"{value[:4]}-{value[4:6]}-{value[6:]}")


def _partitions(root: Path) -> tuple[list[Path], list[date]]:
    paths = sorted(
        path
        for year in root.iterdir()
        if year.is_dir() and year.name.isdigit()
        for path in year.glob("hs_quant_base_*.json")
    )
    dates = [_partition_date(path) for path in paths]
    if not paths or dates != sorted(set(dates)):
        raise ValueError("PIT partitions must be present, unique, and sorted")
    return paths, dates


def _slots() -> tuple[str, ...]:
    result: list[str] = []
    for start, end in SESSIONS:
        sh, sm = (int(value) for value in start.split(":"))
        eh, em = (int(value) for value in end.split(":"))
        current, stop = sh * 60 + sm, eh * 60 + em
        while current <= stop:
            result.append(f"{current // 60:02d}{current % 60:02d}")
            current += 1
    return tuple(result)


SLOTS = _slots()
SLOT_INDEX = {slot: index for index, slot in enumerate(SLOTS)}
SESSION_RANGES = ((0, 120), (120, 236))


def _parse_rows(record: dict, signal_date: date) -> dict:
    info = record.get("i") or {}
    day = signal_date.strftime("%Y%m%d")
    amounts = np.full(236, np.nan, dtype=np.float64)
    opens = np.full(236, np.nan, dtype=np.float64)
    closes = np.full(236, np.nan, dtype=np.float64)
    present = np.zeros(236, dtype=bool)
    duplicate = np.zeros(236, dtype=bool)
    for row in record.get("d") or []:
        if len(row) < 7:
            continue
        stamp = str(row[0])
        if len(stamp) != 14 or not stamp.isdigit() or stamp[:8] != day or stamp[12:] != "00":
            continue
        slot = SLOT_INDEX.get(stamp[8:12])
        if slot is None:
            continue
        if present[slot]:
            duplicate[slot] = True
            continue
        present[slot] = True
        try:
            op, close, high, low, amount = (float(row[i]) for i in (1, 2, 3, 4, 6))
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(amount) and amount >= 0:
            amounts[slot] = amount
        if (
            all(math.isfinite(value) and value > 0 for value in (op, close, high, low))
            and high >= max(op, close)
            and low <= min(op, close)
            and high >= low
        ):
            opens[slot], closes[slot] = op, close
    certified = (
        info.get("trade_date") == day
        and info.get("feature_frequency") == "daily"
        and info.get("feature_cutoff") == "after_close"
        and info.get("front_adjusted") is False
        and info.get("adjustment_basis_uses_future_actions") is False
    )
    if not certified:
        amounts[:] = np.nan
        opens[:] = np.nan
        closes[:] = np.nan
    positive = np.isfinite(amounts) & (amounts > 0)
    valid = positive & np.isfinite(opens) & np.isfinite(closes) & ~duplicate
    returns = np.full(236, np.nan)
    returns[valid] = np.log(closes[valid] / opens[valid])
    return {
        "info": info,
        "amounts": amounts,
        "opens": opens,
        "closes": closes,
        "returns": returns,
        "valid": valid,
        "positive": positive,
        "duplicate_any": bool(duplicate.any()),
        "complete": bool(present.all() and not duplicate.any()),
    }


def _correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3:
        return None
    xc, yc = x - x.mean(), y - y.mean()
    denominator = float(np.sqrt((xc @ xc) * (yc @ yc)))
    return float((xc @ yc) / denominator) if denominator > 0 else None


def _ols_slope(x: np.ndarray, r: np.ndarray) -> float | None:
    if len(x) != len(r) or len(x) < 2:
        return None
    xc, rc = x - x.mean(), r - r.mean()
    denominator = float(xc @ xc)
    if denominator <= 0 or not math.isfinite(denominator):
        return None
    slope = float((xc @ rc) / denominator)
    return slope if math.isfinite(slope) else None


def _fixed_window_return(parsed: dict) -> float | None:
    first, last = SLOT_INDEX["0931"], SLOT_INDEX["1456"]
    if not parsed["valid"][first] or not parsed["valid"][last]:
        return None
    return float(np.log(parsed["closes"][last] / parsed["opens"][first]))


def _append_history_amounts(history: deque, amounts: np.ndarray, duplicate_any: bool) -> None:
    history.append(amounts.copy() if not duplicate_any else np.full(236, np.nan))


def _market_proxy_matrix(returns: list[np.ndarray]) -> np.ndarray:
    if not returns:
        return np.empty((0, 236), dtype=float)
    return np.stack(returns).astype(float)


def _has_minimum_observations(count: int) -> bool:
    return count >= MIN_OBSERVATIONS


def _jackknife_correlation(x: np.ndarray, y: np.ndarray) -> tuple[float | None, dict]:
    rho = _correlation(x, y)
    if rho is None or len(x) <= 3:
        return rho, {"max_abs_change": None, "sign_flip": None, "relative_change": None}
    sx, sy = float(x.sum()), float(y.sum())
    sxx, syy, sxy = float(x @ x), float(y @ y), float(x @ y)
    values = []
    for i in range(len(x)):
        n = len(x) - 1
        mx, my = (sx - x[i]) / n, (sy - y[i]) / n
        xx = sxx - x[i] * x[i] - n * mx * mx
        yy = syy - y[i] * y[i] - n * my * my
        xy = sxy - x[i] * y[i] - n * mx * my
        denominator = math.sqrt(max(0.0, xx * yy))
        values.append(xy / denominator if denominator > 0 else math.nan)
    valid = np.asarray(values, dtype=float)
    valid = valid[np.isfinite(valid)]
    if not len(valid):
        return rho, {"max_abs_change": None, "sign_flip": None, "relative_change": None}
    changes = np.abs(rho - valid)
    return rho, {
        "max_abs_change": float(changes.max()),
        "sign_flip": bool(np.any(np.sign(valid) != np.sign(rho))),
        "relative_change": float(changes.max() / abs(rho)) if rho else None,
        "deleted_score": float(valid[np.argmax(changes)]),
    }


def _return_decomposition(parsed: dict) -> dict:
    intra, gap, close_to_close = [], [], []
    zero_return = 0
    positive_minutes = 0
    for start, end in SESSION_RANGES:
        for slot in range(start, end):
            if not parsed["valid"][slot]:
                continue
            positive_minutes += 1
            if parsed["returns"][slot] == 0:
                zero_return += 1
            if slot == start or not parsed["valid"][slot - 1]:
                continue
            intra_return = parsed["returns"][slot]
            gap_return = math.log(parsed["opens"][slot] / parsed["closes"][slot - 1])
            intra.append(intra_return)
            gap.append(gap_return)
            close_to_close.append(intra_return + gap_return)
    intra_arr, gap_arr, cc_arr = map(np.asarray, (intra, gap, close_to_close))
    return {
        "rv_intra": float(intra_arr @ intra_arr) if len(intra_arr) else None,
        "rv_gap": float(gap_arr @ gap_arr) if len(gap_arr) else None,
        "rv_cc": float(cc_arr @ cc_arr) if len(cc_arr) else None,
        "cross_term": float(2 * (intra_arr @ gap_arr)) if len(intra_arr) else None,
        "zero_return_share": zero_return / positive_minutes if positive_minutes else None,
        "positive_minutes": positive_minutes,
    }


def _quadrants(x: np.ndarray, r: np.ndarray, amounts: np.ndarray) -> dict:
    x_centered, r_centered = x - x.mean(), r - r.mean()
    total_amount = float(amounts.sum())
    result = {}
    masks = {
        "q1_x_pos_r_pos": (x > 0) & (r > 0),
        "q2_x_pos_r_neg": (x > 0) & (r < 0),
        "q3_x_neg_r_neg": (x < 0) & (r < 0),
        "q4_x_neg_r_pos": (x < 0) & (r > 0),
    }
    covariance = x_centered * r_centered
    for name, mask in masks.items():
        result[f"{name}_count"] = int(mask.sum())
        result[f"{name}_share"] = float(mask.mean()) if len(mask) else None
        result[f"{name}_return_sum"] = float(r[mask].sum()) if mask.any() else 0.0
        result[f"{name}_amount_share"] = (
            float(amounts[mask].sum() / total_amount) if total_amount else None
        )
        result[f"{name}_covariance_contribution"] = float(covariance[mask].sum())
    return result


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_audit(
    input_root: Path,
    references_root: Path,
    output_root: Path,
    *,
    timeout_seconds: float = 5400,
) -> Path:
    paths, dates = _partitions(input_root.resolve())
    date_index = {day: index for index, day in enumerate(dates)}
    target_indices = [
        index for index, day in enumerate(dates) if date(2021, 1, 1) <= day <= date(2025, 12, 31)
    ]
    sample_indices = {
        index
        for index in target_indices
        if (index - target_indices[0]) % 20 == 0
        or (index > 0 and dates[index].year != dates[index - 1].year)
    }
    if target_indices[0] < HISTORY_DAYS:
        raise ValueError("The input needs 20 warm-up sessions before 2021")
    first, last = target_indices[0] - HISTORY_DAYS, target_indices[-1]
    listing_dates, _, reference_records = _reference_inputs(references_root.resolve())
    audit_id = f"r18_a2_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    final_root = output_root.resolve() / audit_id
    final_root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + timeout_seconds
    state: dict[str, dict] = {}
    diagnostics, daily_rows = [], []
    slot_deletion_rows, market_rows = [], []
    input_manifest = []
    progress = final_root / "progress.json"

    for position in range(first, last + 1):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"A2 audit exceeded {timeout_seconds} seconds")
        path, signal_date = paths[position], dates[position]
        digest = hashlib.sha256()
        day_scores, day_rows, day_returns, day_arrays = {}, [], {}, {}
        with path.open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                digest.update(line)
                payload = _loads(line)
                for symbol, record in payload.items():
                    if len(symbol) != 6 or not symbol.isdigit():
                        continue
                    parsed = _parse_rows(record, signal_date)
                    current = parsed["amounts"]
                    item = state.setdefault(
                        symbol, {"history": deque(maxlen=HISTORY_DAYS), "last": None}
                    )
                    if item["last"] is not None:
                        gap = position - item["last"] - 1
                        if gap >= HISTORY_DAYS:
                            item["history"].clear()
                        for _ in range(min(gap, HISTORY_DAYS)):
                            item["history"].append(np.full(236, np.nan))
                    age = _stock_age(symbol, date_index[signal_date], dates, listing_dates)
                    eligible, _ = _eligible_stock(
                        symbol, parsed["info"], parsed["info"].get("post_close", {}), age
                    )
                    if (
                        position in sample_indices
                        and eligible
                        and not parsed["duplicate_any"]
                        and len(item["history"]) == HISTORY_DAYS
                    ):
                        history = np.stack(tuple(item["history"]))
                        positive_history = np.isfinite(history) & (history > 0)
                        counts = positive_history.sum(axis=0)
                        medians = np.full(236, np.nan)
                        for slot in range(236):
                            values = history[:, slot][positive_history[:, slot]]
                            if len(values) >= MIN_HISTORY:
                                medians[slot] = float(np.median(values))
                        use = parsed["valid"] & np.isfinite(medians) & (medians > 0)
                        slots = np.flatnonzero(use)
                        if _has_minimum_observations(len(slots)):
                            x = np.log(current[slots] / medians[slots])
                            r = parsed["returns"][slots]
                            variance = float(np.var(x))
                            sd_r = float(np.std(r, ddof=1))
                            rho, jack = _jackknife_correlation(x, r)
                            if rho is not None and variance > VAR_FLOOR and sd_r > 0:
                                decomposition = _return_decomposition(parsed)
                                quadrants = _quadrants(x, r, current[slots])
                                row = {
                                    "date": signal_date.isoformat(),
                                    "symbol": symbol,
                                    "score_std": rho,
                                    "beta_raw": _ols_slope(x, r),
                                    "n_observations": len(slots),
                                    "history_min": int(counts[slots].min()),
                                    "var_x": variance,
                                    "sd_r": sd_r,
                                    "intraday_return": _fixed_window_return(parsed),
                                    "total_volatility": float(np.sqrt(np.sum(r * r))),
                                    "upside_volatility": float(np.sqrt(np.sum(r[r > 0] ** 2))),
                                    "market_cap": parsed["info"]
                                    .get("post_close", {})
                                    .get("circ_mv"),
                                    "industry": parsed["info"].get("industry_name"),
                                    **jack,
                                    **decomposition,
                                    **quadrants,
                                }
                                day_scores[symbol] = row
                                day_rows.append(row)
                                day_returns[symbol] = parsed["returns"]
                                day_arrays[symbol] = (slots, x, r)
                    _append_history_amounts(item["history"], current, parsed["duplicate_any"])
                    item["last"] = position
        if position in sample_indices:
            positives = {symbol: row for symbol, row in day_scores.items() if row["score_std"] > 0}
            top = sorted(positives, key=lambda symbol: (-positives[symbol]["score_std"], symbol))[
                :100
            ]
            top_set = set(top)
            universe = list(day_scores.values())
            for row in universe:
                row["is_top100_std"] = row["symbol"] in top_set
            proxy_matrix = _market_proxy_matrix(list(day_returns.values()))
            proxy = (
                np.nanmedian(proxy_matrix, axis=0) if len(proxy_matrix) else np.full(236, np.nan)
            )
            proxy_counts = (
                np.isfinite(proxy_matrix).sum(axis=0) if len(proxy_matrix) else np.zeros(236)
            )
            trimmed = np.full(236, np.nan)
            breadth = np.full(236, np.nan)
            for slot in range(236):
                values = proxy_matrix[:, slot]
                values = values[np.isfinite(values)]
                if len(values):
                    low, high = np.quantile(values, [0.05, 0.95])
                    trimmed_values = values[(values >= low) & (values <= high)]
                    trimmed[slot] = float(trimmed_values.mean()) if len(trimmed_values) else np.nan
                    breadth[slot] = float((np.sum(values > 0) - np.sum(values < 0)) / len(values))
            market_rows.append(
                {
                    "date": signal_date.isoformat(),
                    "proxy_valid_slot_count": int(np.isfinite(proxy).sum()),
                    "proxy_median_return": float(np.nanmedian(proxy))
                    if np.isfinite(proxy).any()
                    else None,
                    "proxy_zero_share": float(np.mean(proxy[np.isfinite(proxy)] == 0))
                    if np.isfinite(proxy).any()
                    else None,
                    "proxy_min_cross_section_count": int(proxy_counts[np.isfinite(proxy)].min())
                    if np.isfinite(proxy).any()
                    else 0,
                    "trimmed_mean_nonzero_share": float(np.mean(trimmed[np.isfinite(trimmed)] != 0))
                    if np.isfinite(trimmed).any()
                    else None,
                    "breadth_nonzero_share": float(np.mean(breadth[np.isfinite(breadth)] != 0))
                    if np.isfinite(breadth).any()
                    else None,
                    "trimmed_mean_abs_median": float(np.nanmedian(np.abs(trimmed)))
                    if np.isfinite(trimmed).any()
                    else None,
                    "breadth_abs_median": float(np.nanmedian(np.abs(breadth)))
                    if np.isfinite(breadth).any()
                    else None,
                }
            )
            for label, slot in (
                ("09:31", SLOT_INDEX["0931"]),
                ("10:00", SLOT_INDEX["1000"]),
                ("13:01", SLOT_INDEX["1301"]),
                ("14:56", SLOT_INDEX["1456"]),
            ):
                deleted_scores = {}
                for symbol, (used_slots, x, r) in day_arrays.items():
                    keep = used_slots != slot
                    deleted_scores[symbol] = _correlation(x[keep], r[keep])
                deleted_positive = {
                    symbol: score
                    for symbol, score in deleted_scores.items()
                    if score is not None and score > 0
                }
                deleted_top = sorted(
                    deleted_positive,
                    key=lambda symbol: (-deleted_positive[symbol], symbol),
                )[:100]
                slot_deletion_rows.append(
                    {
                        "date": signal_date.isoformat(),
                        "deleted_slot": label,
                        "original_top100_retention": len(set(top) & set(deleted_top)) / 100,
                        "deleted_positive_count": len(deleted_positive),
                        "deleted_top100_count": len(deleted_top),
                        "cross_section_valid_count": len(deleted_scores),
                    }
                )
            daily_rows.append(
                {
                    "date": signal_date.isoformat(),
                    "eligible_scored": len(day_scores),
                    "positive_score_count": len(positives),
                    "positive_top100_count": len(top),
                    "top100_negative_share": 0.0,
                    "min_positive_score": min(
                        (row["score_std"] for row in positives.values()), default=None
                    ),
                    "median_positive_score": float(
                        np.median([row["score_std"] for row in positives.values()])
                    )
                    if positives
                    else None,
                    "p95_positive_score": float(
                        np.quantile([row["score_std"] for row in positives.values()], 0.95)
                    )
                    if positives
                    else None,
                    "mean_zero_return_share": float(
                        np.mean([row["zero_return_share"] for row in day_rows])
                    )
                    if day_rows
                    else None,
                    "mean_rv_intra": float(np.mean([row["rv_intra"] for row in day_rows]))
                    if day_rows
                    else None,
                    "mean_rv_gap": float(np.mean([row["rv_gap"] for row in day_rows]))
                    if day_rows
                    else None,
                    "mean_rv_cc": float(np.mean([row["rv_cc"] for row in day_rows]))
                    if day_rows
                    else None,
                }
            )
            diagnostics.extend(day_rows)
        input_manifest.append(
            {"date": signal_date.isoformat(), "path": str(path), "sha256": digest.hexdigest()}
        )
        if position % 20 == 0 or position == last:
            progress.write_text(
                json.dumps(
                    {
                        "status": "running",
                        "processed": position - first + 1,
                        "total": last - first + 1,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    _write_csv(final_root / "daily_coverage.csv", daily_rows)
    _write_csv(final_root / "security_diagnostics.csv", diagnostics)
    _write_csv(final_root / "partition_manifest.csv", input_manifest)
    _write_csv(final_root / "global_slot_deletion.csv", slot_deletion_rows)
    _write_csv(final_root / "market_proxy.csv", market_rows)
    summary = {
        "status": "complete",
        "audit_id": audit_id,
        "signal_dates": len(sample_indices),
        "scanned_partitions": last - first + 1,
        "history_days": HISTORY_DAYS,
        "minimum_history_samples": MIN_HISTORY,
        "minimum_observations": MIN_OBSERVATIONS,
        "variance_floor": VAR_FLOOR,
        "slots": 236,
        "score": "Pearson correlation of x=ln(amount/median_positive_history) and r=ln(close/open)",
        "evaluation_labels_accessed": False,
        "evaluation_dataset_directory_opened": False,
        "source_files_modified": False,
        "reference_files": reference_records,
        "runtime_seconds": time.monotonic() - started,
        "limitations": [
            "Timestamp interval meaning remains unverified; 14:57-15:00 is excluded as the closing auction.",
            "This A2 implementation uses the currently registered 236-slot window.",
            "No future labels or performance metrics are read or computed.",
        ],
    }
    (final_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    progress.write_text(
        json.dumps(
            {"status": "complete", "processed": last - first + 1, "total": last - first + 1},
            indent=2,
        ),
        encoding="utf-8",
    )
    return final_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--references-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=5400)
    args = parser.parse_args()
    result = run_audit(
        args.input_root,
        args.references_root,
        args.output_root,
        timeout_seconds=args.timeout_seconds,
    )
    print(result)


if __name__ == "__main__":
    main()
