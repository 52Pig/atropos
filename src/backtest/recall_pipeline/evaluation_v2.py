"""Offline next-session high stress labels from prepared raw daily PIT bars."""

from __future__ import annotations

import gzip
import json
import logging
import shutil
import time
import uuid
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from execution.cost import stress_net_return
from execution.market_rules import (
    BEIJING_30_PCT_DATE,
    CHINEXT_REFORM_DATE,
    daily_limit_cents,
    is_beijing_symbol,
    price_limit_ratio,
)
from .storage import sha256_file

logger = logging.getLogger(__name__)


def _reference_rows(root, name, hashes, check):
    for path in sorted((root / name).glob("*.json.gz")):
        check()
        hashes[str(path)] = sha256_file(path)
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            payload = json.load(stream)
        response = payload["response"]
        if response["code"] != 0 or payload["request"]["api_name"] != name:
            raise ValueError(f"Invalid reference response: {path}")
        data = response["data"]
        for row in data["items"]:
            yield dict(zip(data["fields"], row))


def _references(root, hashes, check):
    def rows(name):
        return _reference_rows(root, name, hashes, check)

    calendar = {
        r["cal_date"]: int(r["is_open"]) for r in rows("trade_cal") if r["exchange"] == "SSE"
    }
    sessions = sorted(
        pd.to_datetime(k, format="%Y%m%d").date().isoformat() for k, v in calendar.items() if v
    )
    aliases, listings, limits = {}, {}, {}
    for r in rows("stock_basic"):
        code = r["ts_code"][:6]
        if r.get("list_date"):
            if listings.setdefault(code, r["list_date"]) != r["list_date"]:
                raise ValueError(f"Conflicting listing dates: {code}")
    for r in rows("bse_mapping"):
        old, new = r["o_code"][:6], r["n_code"][:6]
        if aliases.setdefault(old, new) != new:
            raise ValueError(f"Ambiguous symbol change: {old}")
        listings[new] = r["list_date"]
    if len(set(aliases.values())) != len(aliases):
        raise ValueError("Ambiguous BSE symbol mapping")
    for r in rows("stk_limit"):
        code = r["ts_code"][:6]
        if r.get("up_limit") and r.get("down_limit"):
            key = (aliases.get(code, code), r["trade_date"])
            pair = tuple(round(float(r[k]) * 100) for k in ("up_limit", "down_limit"))
            if limits.setdefault(key, pair) != pair:
                raise ValueError(f"Conflicting price limits: {key}")
    return sessions, aliases, listings, limits


def _load_market(root, refs, hashes, check):
    sessions, aliases, listings, limits = refs
    source = root / "pit_conversion_manifest.json"
    hashes[str(source)] = sha256_file(source)
    manifest = json.loads(source.read_text(encoding="utf-8"))
    if (
        manifest["conversion"]["adj_factor"] != "adjustment_weight"
        or "future_actions=false" not in manifest["conversion"]["adjustment_weight"]
    ):
        raise ValueError("Expected prepared PIT raw prices with dated adjustment weights")
    dates = [d for d in sessions if manifest["period"][0] <= d <= manifest["period"][1]]
    daily = root / "daily_market"
    benchmark = daily / "000300.csv"
    hashes[str(benchmark)] = sha256_file(benchmark)
    if (
        not dates
        or dates != pd.read_csv(benchmark, usecols=["date"]).date.tolist()
        or [
            Path(p["path"]).stem[-8:] for p in manifest["partitions"] if p["path"].endswith(".json")
        ]
        != [d.replace("-", "") for d in dates]
    ):
        raise ValueError("PIT, benchmark and independent trading calendar must match")
    ids = {d: i for i, d in enumerate(dates)}
    files = sorted(p for p in daily.glob("*.csv") if p != benchmark)
    symbols = sorted({aliases.get(f.stem, f.stem) for f in files})
    ix = {s: i for i, s in enumerate(symbols)}
    shape = (len(dates), len(symbols))
    raw = np.full((*shape, 8), np.nan)
    codes = np.zeros(shape, dtype=np.int32)
    observed = 0
    for n, path in enumerate(files):
        check()
        hashes[str(path)] = sha256_file(path)
        j = ix[aliases.get(path.stem, path.stem)]
        frame = pd.read_csv(path, index_col="date")
        rows = np.array([ids[d] for d in frame.index], dtype=int)
        if not frame.index.is_unique:
            raise ValueError(f"Duplicate security and date: {path}")
        observed += len(rows)
        values = frame[
            ["open", "high", "low", "close", "volume", "amount", "adj_factor", "prev_close"]
        ].to_numpy(float)
        overlap = codes[rows, j] != 0
        if overlap.any() and not np.allclose(
            raw[rows[overlap], j, :7], values[overlap, :7], rtol=0, atol=1e-6
        ):
            raise ValueError(f"Conflicting BSE aliases: {path}")
        raw[rows, j] = values
        codes[rows, j] = int(path.stem)
        if n % 1000 == 0:
            logger.info("Read %d/%d securities", n, len(files))
    if observed != manifest["stock_days"] or not codes.any(axis=1).all():
        raise ValueError("Incomplete prepared market")
    status = root / "point_in_time_status.csv"
    hashes[str(status)] = sha256_file(status)
    st = np.full(shape, -2, dtype=np.int8)
    for frame in pd.read_csv(status, dtype=str, chunksize=200000):
        check()
        ii = frame.date.map(ids).to_numpy(int)
        jj = frame.symbol.map(lambda s: ix[aliases.get(s, s)]).to_numpy(int)
        flags = frame.is_st.str.lower().map({"true": 1, "false": 0}).fillna(-1).to_numpy(int)
        batch = pd.DataFrame({"key": ii * len(symbols) + jj, "flag": flags})
        if (
            (codes[ii, jj] == 0).any()
            or ((st[ii, jj] != -2) & (st[ii, jj] != flags)).any()
            or batch.drop_duplicates().key.duplicated().any()
        ):
            raise ValueError("Ambiguous or mismatched PIT status")
        st[ii, jj] = flags
    # The prepared status file contains transitions, not daily snapshots.
    for i in range(1, len(dates)):
        st[i] = np.where(st[i] == -2, st[i - 1], st[i])
    listed = np.array(
        [
            np.searchsorted(
                sessions, pd.to_datetime(listings[s], format="%Y%m%d").date().isoformat()
            )
            if s in listings
            else len(sessions)
            for s in symbols
        ]
    )
    age = np.arange(len(dates))[:, None] + sessions.index(dates[0]) - listed
    return dates, np.array(symbols), codes, raw, st, age, limits


def _execution_states(dates, symbols, codes, raw, st, age, limits, check):
    shape = codes.shape
    upper = np.zeros(shape, dtype=np.int64)
    lower = upper.copy()
    source = np.zeros(shape, dtype=np.int8)
    bj = np.array([is_beijing_symbol(s) for s in symbols])
    rates = {}
    for i, day in enumerate(dates):
        check()
        dt = date.fromisoformat(day)
        regime = (dt >= CHINEXT_REFORM_DATE, dt >= BEIJING_30_PCT_DATE)
        if regime not in rates:
            rates[regime] = np.array([round(price_limit_ratio(s, dt) * 100) for s in symbols])
        ref = np.rint(raw[i, :, 7] * 100)
        if i:
            same = raw[i, :, 6] == raw[i - 1, :, 6]
            ref = np.where((ref > 0) | ~same, ref, np.rint(raw[i - 1, :, 3] * 100))
        known = (ref > 0) & np.isfinite(ref) & (st[i] >= 0) & (age[i] >= 5) & (~bj | regime[1])
        upper[i], lower[i] = daily_limit_cents(
            np.where(known, ref, 0).astype(np.int64), rates[regime], st[i] == 1
        )
        source[i, known] = 1
    ix = {s: i for i, s in enumerate(symbols)}
    ids = {d.replace("-", ""): i for i, d in enumerate(dates)}
    for (sym, day), (up, down) in limits.items():
        if day in ids and sym in ix and up > down > 0:
            key = ids[day], ix[sym]
            upper[key], lower[key], source[key] = up, down, 2
    px = np.rint(raw[:, :, :4] * 100)
    good = (
        np.isfinite(raw[:, :, :5]).all(axis=2)
        & (px[:, :, 2] > 0)
        & (px[:, :, 1] >= np.maximum(px[:, :, 0], px[:, :, 3]))
        & (px[:, :, 2] <= np.minimum(px[:, :, 0], px[:, :, 3]))
        & (raw[:, :, 6] > 0)
        & np.isfinite(raw[:, :, 6])
    )
    uncertain = (source == 0) | ~good | (px[:, :, 1] > upper) | (px[:, :, 2] < lower)
    entry = np.where(uncertain, 0, np.where(px[:, :, 0] >= upper, 2, 1))
    exit_state = np.where(uncertain, 0, np.where(px[:, :, 3] <= lower, 3, 1))
    halted = (codes != 0) & (raw[:, :, 4] == 0)
    for array in (entry, exit_state):
        array[halted] = 4
        array[(codes == 0) | (raw[:, :, 4] < 0)] = 0
    return entry, exit_state, source, upper, lower


def _day(i, market, states, min_age, top):
    dates, symbols, codes, raw, st, age, _ = market
    entry, exit_state, source, upper, lower = states
    present = codes[i] != 0
    active = present & (st[i] == 0) & (age[i] >= min_age)
    ok = (
        active
        & (raw[i, :, 4] > 0)
        & np.isfinite(raw[i, :, 4])
        & (raw[i, :, 3] > 0)
        & np.isfinite(raw[i, :, 3])
    )
    j = np.flatnonzero(ok)
    matured = i + 5 < len(dates)
    signal = dates[i]
    symbol_values = codes[i, j].astype(str)
    if j.size:
        symbol_values = np.char.zfill(symbol_values, 6)
    frame = pd.DataFrame({"symbol": symbol_values, "security_id": symbols[j]})
    frame["signal_date"] = signal
    frame["signal_close"] = np.round(raw[i, j, 3], 2)
    frame["adv20"] = np.mean(raw[i - 19 : i + 1, j, 5], axis=0) if i >= 19 else np.nan
    frame["entry_date"] = dates[i + 1] if i + 1 < len(dates) else ""
    frame["forward_end_date"] = dates[i + 5] if matured else ""
    frame["label_status"] = "not_matured"
    frame["recall_target"] = ""
    frame["rank_target"] = ""
    frame["forward_return_5d"] = np.nan
    frame["reason"] = "not_matured"
    if matured:
        a, b = i + 1, i + 5
        buy, sell = entry[a, j], exit_state[b, j]
        blocked = (buy >= 2) | (sell >= 2)
        unknown = ((buy == 0) | (sell == 0)) & ~blocked
        trade = (buy == 1) & (sell == 1)
        names = np.array(["unknown", "ok", "open_limit_up", "close_limit_down", "suspended"])
        origin = np.array(["unknown", "estimated", "published"])
        frame["entry_state"] = names[buy]
        frame["exit_state"] = names[sell]
        frame["entry_limit_source"] = origin[source[a, j]]
        frame["exit_limit_source"] = origin[source[b, j]]
        frame["entry_limit_up"] = np.where(source[a, j], upper[a, j] / 100, np.nan)
        frame["exit_limit_down"] = np.where(source[b, j], lower[b, j] / 100, np.nan)
        frame["entry_volume"] = raw[a, j, 4]
        frame["exit_volume"] = raw[b, j, 4]
        high, op, close = [np.rint(raw[t, j, col] * 100) for t, col in ((a, 1), (a, 0), (b, 3))]
        frame["entry_high"] = high / 100
        frame["entry_open"] = op / 100
        frame["exit_close"] = close / 100
        frame["entry_factor"] = raw[a, j, 6]
        frame["exit_factor"] = raw[b, j, 6]
        end = close * raw[b, j, 6]
        start = high * raw[a, j, 6]
        with np.errstate(invalid="ignore", divide="ignore"):
            gross = end / start - 1
            frame["open_return_5d"] = np.where(trade, end / (op * raw[a, j, 6]) - 1, np.nan)
            frame["overnight_gap"] = (
                op * raw[a, j, 6] / (np.rint(raw[i, j, 3] * 100) * raw[i, j, 6]) - 1
            )
        hits = trade & (end * 100 > start * 103)
        # Binary floating point must not flip exactly 3% into a hit.
        for k in np.flatnonzero(trade & np.isclose(gross, 0.03, rtol=0, atol=1e-12)):
            num = Decimal(int(close[k])) * Decimal(str(raw[b, j[k], 6]))
            den = Decimal(int(high[k])) * Decimal(str(raw[a, j[k], 6]))
            hits[k] = num * 100 > den * 103
            gross[k] = float(num / den - 1)
        frame["forward_return_5d"] = np.where(trade, gross, np.nan)
        frame["label_status"] = np.where(unknown, "unknown", "valid")
        frame["reason"] = np.select(
            [buy >= 2, sell >= 2, buy == 0, sell == 0, hits],
            [names[buy], names[sell], "unknown_entry", "unknown_exit", "hit"],
            default="below_or_equal_threshold",
        )
        frame["recall_target"] = np.where(unknown, "", np.where(hits, "true", "false"))
        frame["rank_target"] = np.where(unknown, "", "false")
        ranked = frame[hits].sort_values(["forward_return_5d", "symbol"], ascending=[False, True])
        frame.loc[ranked.index[:top], "rank_target"] = "true"
        frame["net_return_5d"] = stress_net_return(high / 100, close / 100, gross, trade)
        frame["delayed_exit_days"] = np.nan
        frame["delayed_exit_return"] = np.nan
        pending = (buy == 1) & (sell >= 2)
        for t in range(b + 1, min(b + 21, len(dates))):
            if not pending.any():
                break
            pending &= exit_state[t, j] != 0
            filled = pending & (exit_state[t, j] == 1)
            frame.loc[filled, "delayed_exit_days"] = t - b
            frame.loc[filled, "delayed_exit_return"] = (
                np.rint(raw[t, j[filled], 3] * 100) * raw[t, j[filled], 6] / start[filled] - 1
            )
            pending &= ~filled
    valid = int((frame.label_status == "valid").sum())
    hits = int((frame.recall_target == "true").sum())
    summary = dict(
        signal_date=signal,
        forward_end_date=dates[i + 5] if matured else "",
        observed_symbols=int(present.sum()),
        st_symbols_excluded=int((present & (st[i] == 1)).sum()),
        young_symbols_excluded=int(
            (present & (st[i] == 0) & (age[i] >= 0) & (age[i] < min_age)).sum()
        ),
        zero_volume_symbols_excluded=int((active & (raw[i, :, 4] == 0)).sum()),
        unknown_signal_excluded=int(
            (present & ((st[i] < 0) | (age[i] < 0)) | active & ~ok & (raw[i, :, 4] != 0)).sum()
        ),
        evaluation_universe_size=len(frame),
        valid_labels=valid,
        missing_future_close=int(np.isnan(raw[i + 5, j, 3]).sum()) if matured else 0,
        unknown_labels=int((frame.label_status == "unknown").sum()),
        blocked_labels=valid - int(frame.forward_return_5d.count()),
        recall_target_count=hits,
        rank_target_count=min(hits, top),
        recall_target_rate=hits / valid if valid else "",
        not_matured_symbols=0 if matured else len(frame),
    )
    return frame, summary


FIELDS = "signal_date symbol forward_end_date forward_return_5d recall_target rank_target label_status security_id reason signal_close adv20 entry_date entry_state exit_state entry_limit_source exit_limit_source entry_limit_up exit_limit_down entry_volume exit_volume entry_high entry_open exit_close entry_factor exit_factor open_return_5d overnight_gap net_return_5d delayed_exit_days delayed_exit_return".split()


def build_v2(
    input_root,
    reference_root,
    output_root,
    start,
    end,
    *,
    minimum_listing_sessions=20,
    rank_target_count=20,
    timeout_seconds=900,
):
    """Write a new versioned dataset without mutating the upstream market snapshot."""
    deadline = time.monotonic() + timeout_seconds

    def check():
        if time.monotonic() > deadline:
            raise TimeoutError("v2 label generation timed out")

    if (
        not np.isfinite(timeout_seconds)
        or timeout_seconds <= 0
        or end < start
        or minimum_listing_sessions < 0
        or rank_target_count <= 0
    ):
        raise ValueError("Invalid v2 settings")
    dest = Path(output_root).resolve()
    if dest.exists():
        raise FileExistsError(dest)
    hashes = {}
    refs = _references(Path(reference_root).resolve(), hashes, check)
    market = _load_market(Path(input_root).resolve(), refs, hashes, check)
    dates = market[0]
    selected = [i for i, d in enumerate(dates) if start.isoformat() <= d <= end.isoformat()]
    if (
        not selected
        or selected[0] + 5 >= len(dates)
        or [dates[i] for i in selected]
        != [d for d in refs[0] if start.isoformat() <= d <= end.isoformat()]
        or start.year < int(dates[0][:4])
        or end.year > int(dates[-1][:4])
    ):
        raise ValueError("Requested period outside prepared data or no mature days")
    states = _execution_states(*market, check)
    tmp = dest.with_name(dest.name + ".building-" + uuid.uuid4().hex[:8])
    (tmp / "labels").mkdir(parents=True)
    summaries = []
    counts = Counter()
    try:
        for n, i in enumerate(selected):
            check()
            frame, summary = _day(i, market, states, minimum_listing_sessions, rank_target_count)
            shard = tmp / "labels" / (dates[i][:7].replace("-", "") + ".csv")
            frame.reindex(columns=FIELDS).to_csv(
                shard, mode="a", index=False, header=not shard.exists(), lineterminator="\n"
            )
            counts.update(frame.reason)
            summaries.append(summary)
            if n % 100 == 0:
                logger.info("Labels %s (%d/%d)", dates[i], n + 1, len(selected))
        pd.DataFrame(summaries).to_csv(tmp / "daily_summary.csv", index=False, lineterminator="\n")
        if not sum(r["valid_labels"] for r in summaries):
            raise ValueError("No valid labels, check reference and status coverage")
        outputs = {}
        for path in sorted(tmp.rglob("*.csv")):
            check()
            outputs[path.relative_to(tmp).as_posix()] = sha256_file(path)
        manifest = dict(
            schema_version=2,
            dataset="recall_rank_targets",
            dataset_version="v2",
            symbol_aliases=refs[1],
            period=dict(signal_start=start.isoformat(), signal_end=end.isoformat()),
            target_definition=dict(
                price="adjusted T+5 close / adjusted T+1 high - 1",
                horizon_trading_sessions=5,
                recall_target="entry and exit pass and forward_return_5d > 0.03",
                rank_target_count=rank_target_count,
                rank_target="top gross return among hits, ties by signal symbol",
                execution="block open at upper or exit close at lower limit and confirmed zero volume; unknown excluded",
                net_diagnostic="1000 shares, AShareCostModel defaults, 1bp per side; no impact",
                delayed_exit_cap=20,
            ),
            universe_definition=dict(
                minimum_listing_sessions=minimum_listing_sessions,
                exclude_st=True,
                exclude_zero_volume=True,
            ),
            input_sha256=hashes,
            outputs=outputs,
            storage=dict(label_fields=FIELDS, summary_file="daily_summary.csv"),
            reason_counts=dict(counts),
            signal_days=len(selected),
            label_rows=sum(counts.values()),
            not_matured_signal_days=sum(i + 5 >= len(dates) for i in selected),
        )
        (tmp / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        check()
        tmp.rename(dest)
        return {"output": str(dest), "signal_days": len(selected), "reason_counts": dict(counts)}
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
