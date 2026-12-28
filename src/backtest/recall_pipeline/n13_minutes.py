"""Intraday discovery on pre-frozen N13 universes. No label inputs."""

import hashlib
import io
import os
import time
from operator import itemgetter
from pathlib import Path

import numpy as np
import orjson

from .intraday_price_elasticity_audit import SLOTS
from .n13_validation import digest


def extract(raw, date, symbols):
    slots = [date + s + "00" for s in SLOTS]
    idx = []
    bars = []
    seen = set()
    for line in io.BytesIO(raw):
        ((code, v),) = orjson.loads(line).items()
        if code not in symbols:
            continue
        if code in seen:
            raise ValueError(code)
        seen.add(code)
        info = v["i"]
        if (
            info["trade_date"] != date
            or info["adjustment_basis_uses_future_actions"] is not False
            or info["feature_cutoff"] != "after_close"
        ):
            raise ValueError((date, code))
        rows = v["d"][:236]
        if list(map(itemgetter(0), rows)) != slots:
            continue
        idx.append(symbols[code])
        bars.append(
            (
                rows[0][1],
                list(map(itemgetter(2), rows)),
                list(map(itemgetter(6), rows)),
                list(map(itemgetter(5), rows)),
            )
        )
    if not idx:
        raise ValueError(date)
    op, p, a, vol = (np.asarray(x, dtype=float) for x in zip(*bars))
    ok = (
        (op > 0)
        & np.isfinite(op)
        & ((p > 0) & (a >= 0) & (vol >= 0) & np.isfinite(p + a + vol)).all(1)
        & (a.sum(1) > 0)
        & (vol.sum(1) > 0)
    )
    op, p, a = op[ok], p[ok], a[ok]
    end = p[:, -1]
    w = a / a.sum(1)[:, None]
    avg = (w * p).sum(1)
    delta = np.diff(p, axis=1, prepend=op[:, None])
    flow = w * np.sign(delta)
    out = np.column_stack(
        [
            end / op - 1,
            p[:, 29] / op - 1,
            p[:, 119] / op - 1,
            end / p[:, 209] - 1,
            w[:, :30].sum(1),
            w[:, 210:].sum(1),
            end / avg - 1,
            np.sqrt((w * (p / avg[:, None] - 1) ** 2).sum(1)),
            flow.sum(1),
            sum(s.sum(1) > 0 for s in np.split(flow, [60, 120, 180], axis=1)),
            p[:, :120].min(1) / op - 1,
            end / p.min(1) - 1,
            np.sqrt(((delta / op[:, None]) ** 2).sum(1)),
            end / p.max(1) - 1,
        ]
    )
    return np.asarray(idx)[ok], out


def scan(root, manifest, offset, stride):
    print(os.getpid(), time.ctime(), offset, stride, flush=True)
    cfg = orjson.loads(manifest.read_bytes())
    files = {Path(f["path"]).stem[-8:]: f["sha256"] for f in cfg["partitions"]}
    parent = root.parent / "discovery06"
    path = parent / "activation.npz"
    if digest(path) != orjson.loads((parent / "activation.json").read_bytes())["groups"]:
        raise ValueError("parent")
    with np.load(path) as f:
        days, symbols, g = f["days"], f["symbols"], f["groups"][:, 0]
    for i in range(offset, len(days), stride):
        date = days[i].replace("-", "")
        dest = root / (date + ".npz")
        if dest.exists():
            continue
        use = np.flatnonzero(np.unpackbits(g[i], count=len(symbols)))
        data = (Path(cfg["source"]) / date[:4] / ("hs_quant_base_" + date + ".json")).read_bytes()
        if hashlib.sha256(data).hexdigest() != files[date]:
            raise ValueError(date)
        idx, out = extract(data, date, {symbols[k]: k for k in use})
        del data
        temp = dest.with_suffix(".tmp.npz")
        np.savez(temp, idx=idx, out=out, day=date, sha=files[date])
        temp.replace(dest)
        if (i - offset) // stride % 10 == 0:
            print(i, date, len(idx), len(use), time.ctime(), flush=True)


def patterns(features):
    (
        r,
        early,
        am,
        late,
        front,
        tail,
        premium,
        dispersion,
        flow,
        quarters,
        trough,
        bounce,
        rv,
        draw,
    ) = features.T
    weak = np.median(r) < -0.005
    return {
        "early dip and recover": (early < -0.01) & (r >= 0),
        "heavy morning dip then stabilize": (early < -0.01) & (front >= 0.25) & (r > early),
        "morning low recovered": (trough < -0.02) & (r >= 0),
        "negative AM positive finish": (am < 0) & (r > 0),
        "late rise": late >= 0.005,
        "late rise with volume": (late >= 0.005) & (tail >= 0.15),
        "late reversal": (late >= 0.005) & (r <= 0),
        "late fade": late <= -0.005,
        "positive signed amount": flow > 0.15,
        "positive flow 3 quarters": quarters >= 3,
        "positive flow all quarters": quarters == 4,
        "positive flow flat price": (flow > 0.1) & (abs(r) < 0.01),
        "narrow traded range": dispersion < 0.003,
        "tight and above cost": (dispersion < 0.005) & (premium > 0.003),
        "wide traded range": dispersion >= 0.01,
        "below cost": premium <= -0.01,
        "above cost": premium >= 0.01,
        "weak market positive": weak & (r > 0),
        "weak market near high": weak & (draw >= -0.005),
        "two percent rebound": bounce >= 0.02,
        "volatile path": rv >= 0.025,
        "volatile flat finish": (rv >= 0.025) & (abs(r) < 0.01),
        "volatile negative": (rv >= 0.025) & (r < 0),
        "volatile rebound": (rv >= 0.025) & (bounce >= 0.02),
        "volatile near low": (rv >= 0.025) & (bounce < 0.005),
        "deep pullback": draw <= -0.03,
        "volatile positive": (rv >= 0.025) & (r > 0),
        "high realized volatility": rv >= 0.035,
    }


def freeze_minutes(root, manifest):
    from .n13_validation import write

    parent = root.parent / "discovery06"
    path = parent / "activation.npz"
    if digest(path) != orjson.loads((parent / "activation.json").read_bytes())["groups"]:
        raise ValueError("parent")
    files = {
        Path(f["path"]).stem[-8:]: f["sha256"]
        for f in orjson.loads(manifest.read_bytes())["partitions"]
    }
    with np.load(path) as f:
        days, symbols, g, old = (f[k] for k in ("days", "symbols", "groups", "old"))
    packed = []
    counts = []
    hashes = {}
    for i, day in enumerate(days):
        date = day.replace("-", "")
        cache = root / (date + ".npz")
        hashes[date] = digest(cache)
        with np.load(cache) as c:
            idx, x = c["idx"], c["out"]
            if c["day"].item() != date or c["sha"].item() != files[date]:
                raise ValueError(date)
        eligible, trend = np.unpackbits(g[i, [0, 31]], axis=1, count=len(symbols)).astype(bool)
        if (
            not eligible[idx].all()
            or len(set(idx)) != len(idx)
            or not np.isfinite(x).all()
            or not len(idx)
        ):
            raise ValueError(date)
        counts.append([int(eligible.sum()), len(idx)])
        tests = patterns(x)
        m = np.zeros((len(tests) + 1, len(symbols)), bool)
        m[0, idx] = True
        m[1:, idx] = np.stack(list(tests.values()))
        packed.append(np.packbits(np.vstack([m, m & trend]), axis=1))
    np.savez(root / "activation.npz", days=days, symbols=symbols, groups=packed, old=old)
    write(
        root / "activation.json",
        dict(
            groups=digest(root / "activation.npz"),
            parent=digest(path),
            source=digest(Path(__file__)),
            manifest=digest(manifest),
            cache=hashes,
            counts=counts,
            patterns=["all", *tests],
            criteria=dict(daily=0.20, days=0.8, coverage=0.01),
            block=20,
            seed=13,
            role="diagnostic, no holdings",
        ),
    )


def report(root):
    import pandas as pd

    cfg = orjson.loads((root / "activation.json").read_bytes())
    names = cfg["patterns"]
    size = len(names)
    daily = pd.read_csv(root / "daily.csv")
    summary = pd.read_csv(root / "summary.csv").set_index("group")
    n = daily.pivot(index="day", columns="group", values="n")
    h = daily.pivot(index="day", columns="group", values="hits")
    if n.isna().any().any() or len(n) != 1207:
        raise ValueError("incomplete dates")
    rng = np.random.default_rng(13)
    ix = (rng.integers(len(n) - 19, size=(10000, 61, 1)) + np.arange(20)).reshape(10000, -1)[
        :, : len(n)
    ]
    weights = np.stack([np.bincount(row, minlength=len(n)) for row in ix]).astype(float)
    diffs = {}
    for i, key in enumerate(n.columns):
        ref = n.columns[i // size * size]
        summary.loc[key, "reference"] = ref
        summary.loc[key, "feature"] = names[i % size]
        if ref == key:
            continue
        comp = (h[ref] - h[key]) / (n[ref] - n[key])
        diffs[key] = h[key] / n[key] - comp
        expected = n[key] * h[ref] / n[ref]
        summary.loc[key, "within_lift"] = (
            h[key].sum() / expected.sum() if expected.sum() else np.nan
        )
    delta = pd.DataFrame(diffs)
    years = delta.groupby(delta.index.str[:4]).mean()
    years.T.to_csv(root / "years.csv")
    summary["paired_days"] = delta.count()
    summary["delta_pp"] = 100 * delta.mean()
    summary["worst_pp"] = 100 * years.min()
    den = weights @ delta.notna().to_numpy(float)
    boot = 100 * (weights @ delta.fillna(0).to_numpy()) / np.where(den > 0, den, np.nan)
    tail = 0.025 / len(diffs)
    for q, k in [(tail, "lo_pp"), (1 - tail, "hi_pp")]:
        summary.loc[delta.columns, k] = np.nanquantile(boot, q, axis=0)
    summary["pass_gate"] = (
        summary.reference.ne(summary.index)
        & (summary.daily >= 0.2)
        & (summary.days >= 0.8)
        & (summary.coverage >= 0.01)
    )
    summary.to_csv(root / "indexed.csv")
    total, used = np.sum(cfg["counts"], axis=0)
    print(total, used, "passed", summary.pass_gate.sum())
    cols = [
        "reference",
        "feature",
        "hits",
        "daily",
        "precision",
        "coverage",
        "days",
        "within_lift",
        "paired_days",
        "delta_pp",
        "lo_pp",
        "hi_pp",
        "worst_pp",
        "pass_gate",
    ]
    table = summary[cols].copy()
    for col in ["daily", "precision", "coverage", "days"]:
        table[col] = table[col].map(lambda x: f"{x:.2%}")
    description = cfg.get("description", "M00 为全部合格样本，M29 为其中 A31 组。")
    excluded = "七路" if cfg.get("include_g39") else "七路及 G39"
    html = f"""<!doctype html><meta charset=utf-8><title>N13 · 分钟特征</title>
    <style>body{{font:15px system-ui;margin:3%}}td,th{{padding:6px;white-space:nowrap}}th{{background:#12495c;color:white;position:sticky;top:0}}tr:nth-child(even){{background:#eef6f5}}</style>
    <h1>七路漏选股 · 分钟特征探索</h1>
    <p>2021–2025 共 1,207 日。输入合格 {used:,} / {total:,} 股票日。剔除{excluded}后，{description}每组独立比较同日未满足条件的其余股票。</p>
    <p>日均精度 ≥ 20%、非空日 ≥ 80%、覆盖 767,202 个漏选目标 ≥ 1%，共 {summary.pass_gate.sum()} 项满足。各组可重叠，未截断，不能相加。历史探索，未做独立验证。</p>
    <p>hits 命中股票日，daily 有样本日平均精度，precision 汇总精度，coverage 漏选目标覆盖，days 非空日比例，within_lift 相对同日同组等量随机。paired_days 为两侧均非空的日期数。delta_pp 为配对精度差，lo/hi 为 20 日区块、1 万次、{len(diffs)} 项 Bonferroni 家族 95% 区间，worst_pp 为最差年度差值。稀疏组区间仅供参考。</p>"""
    (root / "report.html").write_text(
        html + table.to_html(float_format=lambda x: f"{x:.3f}", na_rep="—", border=0),
        encoding="utf8",
    )
