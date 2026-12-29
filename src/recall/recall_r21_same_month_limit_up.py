"""R-21 limit events, candidate ranking and published replay."""

from __future__ import annotations

import bisect
import math
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
import csv
import hashlib
import json
from datetime import date
from pathlib import Path

from execution.market_rules import price_limit_ratio

from .base import Factor


ROUTE_NAME = "r21_other_months_excluding_same_month"
ROUTE_VERSION = "0.4.0"


RULE_VERSION = "board_ratio_v2"
LISTING_INITIAL_SESSIONS = 5


def _board_ratio(symbol: str, trade_day: date) -> tuple[str, Decimal]:
    code = symbol[:6]
    if code.startswith(("688", "689")):
        board = "star"
    elif code.startswith(("300", "301", "302")):
        board = "chinext"
    elif code.startswith(("4", "8", "92")):
        board = "beijing"
    else:
        board = "main"
    return board, Decimal(str(price_limit_ratio(code, trade_day)))


def _st_status_on(
    timeline: dict[str, list[tuple[date, bool]]], symbol: str, day: date
) -> bool | None:
    changes = timeline.get(symbol)
    if not changes:
        return None
    position = bisect.bisect_right(changes, (day, True)) - 1
    return changes[position][1] if position >= 0 else None


def _listing_age(
    calendar: list[date], listing_dates: dict[str, date], symbol: str, day: date
) -> int | None:
    listed = listing_dates.get(symbol)
    if listed is None:
        return None
    first_session = bisect.bisect_left(calendar, listed)
    position = bisect.bisect_left(calendar, day)
    if first_session >= len(calendar) or position >= len(calendar) or calendar[position] != day:
        return None
    return position - first_session


def _limit_price(pre_close: float, ratio: Decimal) -> float:
    value = (Decimal(str(pre_close)) * (Decimal("1") + ratio)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    return float(value)


def _minute_ohlc(info: dict, rows: list[list]) -> tuple[float | None, float | None, int]:
    post_close = info.get("post_close") or {}
    weight = info.get("adjustment_weight")
    try:
        weight = float(weight)
    except (TypeError, ValueError):
        return None, None, 0
    if not math.isfinite(weight) or weight <= 0:
        return None, None, 0
    values = []
    highs = []
    last_timestamp = None
    for row in rows:
        if len(row) < 4:
            continue
        try:
            timestamp = str(row[0])
            close = float(row[2]) / weight
            high = float(row[3]) / weight
        except (TypeError, ValueError):
            continue
        values.append(close)
        highs.append(high)
        last_timestamp = timestamp
    day = str(info.get("trade_date") or "")
    if not values or last_timestamp != f"{day}150000":
        return None, None, 0
    expected_close = post_close.get("bar_close")
    expected_high = post_close.get("bar_high")
    if expected_close is not None and abs(values[-1] * weight - float(expected_close)) > 0.02:
        return None, None, 0
    if expected_high is not None and abs(max(highs) * weight - float(expected_high)) > 0.02:
        return None, None, 0
    return values[-1], max(highs), len(values)


def _event_row(
    symbol: str,
    info: dict,
    rows: list[list],
    day: date,
    listing_age: int | None,
    st_timeline: dict[str, list[tuple[date, bool]]],
) -> dict | None:
    if (
        listing_age is None
        or listing_age < LISTING_INITIAL_SESSIONS
        or _st_status_on(st_timeline, symbol, day) is not False
    ):
        return None
    post_close = info.get("post_close") or {}
    pre_close = post_close.get("pre_close")
    try:
        pre_close = float(pre_close)
        adjustment_weight = float(info.get("adjustment_weight"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(adjustment_weight) or adjustment_weight <= 0 or pre_close <= 0:
        return None
    pre_close /= adjustment_weight
    close, high, minute_count = _minute_ohlc(info, rows)
    if close is None or high is None or minute_count < 100:
        return None
    board, ratio = _board_ratio(symbol, day)
    limit_up = _limit_price(pre_close, ratio)
    if close < limit_up:
        return None
    return {
        "symbol": symbol,
        "date": day,
        "board": board,
        "limit_up_price": limit_up,
        "pre_close": pre_close,
        "close": close,
        "high": high,
        "source_type": "minute_derived_board_rule",
        "rule_version": RULE_VERSION,
        "minute_count": minute_count,
    }


def prior_year_daily_events(
    symbol: str,
    signal_year: int,
    rows: list[list[str]],
    calendar: list[date],
    listing_date: date,
) -> list[dict]:
    """Reconstruct prior-year events from unadjusted BaoStock daily records.

    Used for the 1999 warm-up only. Daily records cannot certify minute coverage.
    Reject incomplete histories instead of treating absent records as non-events.
    """
    expected = [d for d in calendar if d.year == signal_year - 1 and d >= listing_date]
    if not expected or [row[0] for row in rows] != [d.isoformat() for d in expected]:
        raise ValueError(f"{symbol}: incomplete or unordered prior-year dates")
    code = ("sh." if symbol.startswith("6") else "sz.") + symbol
    first = bisect.bisect_left(calendar, listing_date)
    events = []
    for day, (_, security, close, preclose, trading, st, volume) in zip(expected, rows):
        if security != code or trading not in ("0", "1") or st not in ("0", "1"):
            raise ValueError(f"{symbol}: invalid security or daily status on {day}")
        if trading == "0" or st == "1":
            continue
        if bisect.bisect_left(calendar, day) - first < LISTING_INITIAL_SESSIONS:
            continue
        last, reference, shares = float(close), float(preclose), float(volume)
        if shares == 0:
            continue
        if not all(math.isfinite(x) and x > 0 for x in (last, reference, shares)):
            raise ValueError(f"{symbol}: invalid daily prices or volume on {day}")
        limit = _limit_price(reference, _board_ratio(symbol, day)[1])
        if last >= limit:
            events.append(
                {
                    "date": day,
                    "symbol": symbol,
                    "close": last,
                    "pre_close": reference,
                    "limit_up_price": limit,
                    "source_type": "baostock_daily_unadjusted",
                }
            )
    return events


def _event_stats(events: dict[tuple[int, int], dict[str, list[dict]]], year: int, month: int):
    same = events.get((year - 1, month), {})
    other: dict[str, list[dict]] = defaultdict(list)
    for (event_year, event_month), rows in events.items():
        if event_year == year - 1 and event_month != month:
            for symbol, values in rows.items():
                other[symbol].extend(values)
    return same, other


def _rank_candidates(stats: dict[str, list[dict]], mode: str, limit: int = 100):
    ranking = []
    for symbol, values in stats.items():
        if not values:
            continue
        dates = sorted(value["date"] for value in values)
        count = len(values)
        last = dates[-1]
        if mode == "presence":
            key = (-last.toordinal(), symbol)
        else:
            key = (-count, -last.toordinal(), symbol)
        ranking.append((key, symbol, count, last))
    ranking.sort(key=lambda item: item[0])
    return [(symbol, float(count), last) for _, symbol, count, last in ranking[:limit]]


def rank_variants(events, day, tradable):
    """Compute the four R21 rankings using only the previous calendar year.

    The published fourth route excludes any stock with a same-month event.
    The caller supplies a T-day tradability predicate, never other holdings.
    """
    same, other = _event_stats(events, day.year, day.month)
    allowed = {s for s in same.keys() | other.keys() if tradable(s)}
    same = {s: v for s, v in same.items() if s in allowed}
    other = {s: v for s, v in other.items() if s in allowed}
    return (
        _rank_candidates(same, "frequency"),
        _rank_candidates(same, "presence"),
        _rank_candidates(other, "frequency"),
        _rank_candidates({s: v for s, v in other.items() if s not in same}, "frequency"),
    )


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
