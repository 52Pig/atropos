"""N13 Tail: independent v2 and frozen v1 replay."""

from collections import defaultdict, deque
from datetime import datetime
import hashlib
from pathlib import Path

try:
    import orjson as json
except ImportError:
    import json

import numpy as np
import pandas as pd

LIMIT = 150
WINDOW = 21
WEIGHT = 400


def score_tail(bars, percentiles, anchor, eligible):
    """Return column indices and raw scores for one session ending at T.

    v1 uses the archived order. v2 passes None to rank by robust volatility.
    Ties retain the frozen panel column order.
    """
    n = len(eligible)
    if bars.shape != (WINDOW, n, 7) or percentiles.shape != (3, n) or eligible.dtype != bool:
        raise ValueError("Expected 21 sessions and matching stock axes")
    if anchor is not None and (
        anchor.shape != (500,)
        or anchor.dtype.kind not in "iu"
        or np.unique(anchor).size != 500
        or np.any(anchor < 0)
        or np.any(anchor >= n)
        or not eligible[anchor].all()
    ):
        raise ValueError("Invalid steadyTilt anchor")
    ids = np.flatnonzero(eligible)
    group_inputs = percentiles[:, ids]
    if not np.isfinite(group_inputs).all() or (group_inputs <= 0).any() or (group_inputs > 1).any():
        raise ValueError("Invalid grouping percentiles")
    data = bars[:, ids].astype(float)
    if not np.isfinite(data).all() or (data <= 0).any():
        raise ValueError("Incomplete eligible history")
    _, high, low, close, _, cash, factor = data.transpose(2, 0, 1)
    h, log_low, c = [np.log(x * factor) for x in (high, low, close)]
    scale = np.maximum(0.003, np.median(h - log_low, axis=0))
    weights = cash / cash.sum(0)
    response = (np.diff(c, axis=0)[1:] * weights[1:-1]).sum(0) / scale
    drop = ((h - c) * weights).sum(0) / scale
    support = (((log_low[:-1] <= c[-1]) & (h[:-1] >= c[-1])) * weights[:-1]).sum(0)
    ranks = pd.DataFrame(np.stack([support, -drop, response])).rank(axis=1, pct=True).to_numpy()
    v, p, a = (group_inputs * 4.999999).astype(int)
    cell = 25 * v + 5 * p + a
    count = np.bincount(cell)[cell]
    centered = []
    for y in ranks - 0.5:
        others = np.bincount(cell, weights=y)[cell] - y
        centered.append(y - others / (count + 9))
    prior = percentiles[0].astype(float)
    prior[~eligible] = -np.inf
    if anchor is None:
        anchor = np.empty(0, dtype=int)
    prior[anchor] = -np.inf
    positions = np.empty(n)
    positions[np.argsort(-prior, kind="stable")] = len(anchor) + np.arange(n)
    positions[anchor] = np.arange(len(anchor))
    scores = -positions[ids] + WEIGHT * np.min(centered, axis=0)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite Tail score")
    top = np.argsort(-scores, kind="stable")
    return ids[top], scores[top]


def select_tail(bars, percentiles, anchor, eligible, *, excluded=None):
    """Apply a current seven-route veto to the frozen order before the daily cap.

    The veto cannot alter archived scores or promote anything outside the
    original eligible pool. With no veto this is the original v1.0.0 replay.
    """
    if anchor is None:
        raise ValueError("Original replay requires the archived anchor")
    ids, scores = score_tail(bars, percentiles, anchor, eligible)
    if excluded is not None:
        if excluded.shape != eligible.shape or excluded.dtype != bool:
            raise ValueError("Expected a boolean exclusion mask on the frozen stock axis")
        keep = ~excluded[ids]
        ids, scores = ids[keep], scores[keep]
    return ids[:100], scores[:100]  # 保留 v1 历史回放口径


def independent_tail(bars, symbols, tradable):
    """Score T-20..T raw OHLC, shares, CNY and dated adjustment weights."""
    n = len(symbols)
    if bars.shape != (WINDOW, n, 7) or tradable.shape != (n,) or tradable.dtype != bool:
        raise ValueError("Expected 21 market sessions and a current tradability mask")
    if n == 0:
        return {}
    if len(set(symbols)) != n:
        raise ValueError("Duplicate security")
    valid = tradable & np.all(np.isfinite(bars) & (bars > 0), axis=(0, 2))
    o, h, low, c = bars[:, :, :4].transpose(2, 0, 1)
    valid &= ((h >= np.maximum(o, c)) & (low <= np.minimum(o, c))).all(0)
    cols = np.flatnonzero(valid & (np.asarray(symbols) != "000300"))
    if not len(cols):
        return {}
    cols = cols[np.argsort(np.asarray(symbols)[cols])]
    data = bars[:, cols].astype(float)
    o, h, low, c = np.log(data[:, :, :4] * data[:, :, 6:]).transpose(2, 0, 1)
    rs = (h - o) * (h - c) + (low - o) * (low - c)
    x = rs[1:] + rs[:-1]

    def pct(values):
        return pd.Series(values).rank(pct=True).to_numpy()

    broad = pct(np.sort(x, axis=0)[3:15].mean(0))
    recent = pct(np.median(x[-5:], axis=0))
    stats = np.stack(
        [
            pct(0.65 * broad + 0.35 * recent),
            pct(data[-1, :, 3]),
            pct(data[:, :, 5].mean(0)),
        ]
    )
    ids, scores = score_tail(data, stats, None, np.ones(len(cols), dtype=bool))
    ids, scores = ids[:LIMIT], scores[:LIMIT]
    if len(ids) != len(scores):
        raise ValueError("Tail score count mismatch")
    return {symbols[cols[i]]: float(score) for i, score in zip(ids, scores)}


def _visible_name(info, key):
    if info.get("historical_name_status") != "available":
        return ""
    for field in ("name_available_date", "name_as_of_date"):
        stamp = info.get(field)
        if not isinstance(stamp, str) or len(stamp) != 8 or not stamp.isdigit() or stamp > key:
            return ""
        if datetime.strptime(stamp, "%Y%m%d").strftime("%Y%m%d") != stamp:
            return ""
    return str(info.get("name") or "").strip().upper()


def _remove_bse_duplicates(rows, groups):
    """Use only same-session evidence, never retrospective symbol mappings."""
    for group in groups.values():
        if len(group) < 2:
            continue
        old = [s for s in group if s.startswith(("4", "8"))]
        new = [s for s in group if s.startswith("920")]
        if len(group) == 2 and len(old) == len(new) == 1 and group[old[0]] == group[new[0]]:
            del rows[new[0]]
        else:
            for symbol in group:
                del rows[symbol]


def read_session(path):
    """Read a single PIT session. Ignore vendor post-close and reference fields."""
    from market_data.prepare_pit_daily import daily_bar

    key = path.stem[-8:]
    day = datetime.strptime(key, "%Y%m%d").date()
    raw = path.read_bytes()
    rows = {}
    groups = defaultdict(dict)
    cutoff = key + "150000"
    for line in raw.splitlines():
        if not line:
            continue
        for symbol, record in json.loads(line).items():
            if len(symbol) != 6 or not symbol.isdigit() or symbol == "000300":
                continue
            info = record["i"]
            if symbol in rows or info["feature_cutoff"] != "after_close":
                raise ValueError((path, symbol))
            anchor = info.get("adjustment_anchor_date")
            if anchor and (len(anchor) != 8 or not anchor.isdigit() or anchor > key):
                raise ValueError(f"Invalid adjustment anchor: {symbol} {key}")
            previous = key + "000000"
            for minute in record["d"]:
                stamp = minute[0]
                if not (len(stamp) == 14 and stamp.isdigit() and previous < stamp <= cutoff):
                    raise ValueError(f"Invalid minute timestamp: {symbol} {key} {stamp}")
                previous = stamp
            try:
                bar, _ = daily_bar({"i": {**info, "post_close": {}}, "d": record["d"]}, day)
            except ValueError as exc:
                if str(exc) not in {"empty minute series", "invalid OHLC ordering"}:
                    raise
                continue
            name = _visible_name(info, key)
            ok = bool(name) and "ST" not in name
            rows[symbol] = (*bar[:7], float(ok))
            if name and info.get("exchange") == "BSE":
                groups[name][symbol] = (bar[6], [r[:7] for r in record["d"]])
    _remove_bse_duplicates(rows, groups)
    if not rows:
        raise ValueError(f"No bars for {key}")
    return key, hashlib.sha256(raw).hexdigest(), list(rows), np.array(list(rows.values()))


def rank_sessions(sessions):
    """Use the last 21 aligned sessions, preserving suspensions as missing rows."""
    if len(sessions) < WINDOW:
        return {}
    window = list(sessions)[-WINDOW:]
    days = [row[0] for row in window]
    if days != sorted(set(days)):
        raise ValueError("Expected increasing trading days")
    symbols = sorted(set.intersection(*(set(row[2]) for row in window)))
    if not symbols:
        return {}
    blocks = []
    for _, _, names, values in window:
        index = {name: i for i, name in enumerate(names)}
        blocks.append(values[[index[s] for s in symbols]])
    data = np.stack(blocks)
    return independent_tail(data[:, :, :7], symbols, data[-1, :, 7] == 1)


def generate_independent(pit_root, trading_days):
    """Yield (date, ordered scores, raw SHA256) from an exchange calendar.

    Supply all sessions, including warmup. Each partition is read once and
    missing files fail closed. No ranking, catalog or label files are needed.
    """
    window = deque(maxlen=WINDOW)
    previous = None
    for day in trading_days:
        if previous is not None and day <= previous:
            raise ValueError("Expected strictly increasing exchange calendar")
        key = day.strftime("%Y%m%d")
        path = Path(pit_root) / key[:4] / f"hs_quant_base_{key}.json"
        row = read_session(path)
        window.append(row)
        yield day, rank_sessions(window), row[1]
        previous = day
