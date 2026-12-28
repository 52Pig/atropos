"""Paired historical diagnostics. No signal selection or candidate generation."""

import pandas as pd
from .n13_evaluation import read


def episodes(x):
    x = x.reset_index(drop=True)
    d = x[x.n > 0].copy()
    d["cluster"] = d.index.to_series().diff().gt(5).cumsum()
    d["precision"] = d.hits / d.n
    rows = []
    for k, v in d.groupby("cluster"):
        rows.append(
            dict(
                cluster=k,
                start=v.day.iloc[0],
                end=v.day.iloc[-1],
                sessions=len(v),
                count=v.n.sum(),
                hits=v.hits.sum(),
                daily=v.precision.mean(),
            )
        )
    if rows:
        largest = max(rows, key=lambda a: a["sessions"])
        d = d[d.cluster != largest["cluster"]]
    return rows, dict(
        clusters=len(rows),
        left_days=len(d),
        left_count=d.n.sum(),
        left_hits=d.hits.sum(),
        left_daily=d.precision.mean(),
    )


def review(root):
    results = []
    clusters = []
    for i in range(15, 21):
        path = root / f"discovery{i}"
        meta = read(path / "activation.json")
        daily = pd.read_csv(path / "daily.csv")
        summary = pd.read_csv(path / "summary.csv")
        period = "2021–25" if i % 2 else "2016–20"
        for r, name in zip(summary.to_dict("records"), meta["patterns"], strict=True):
            group = r["group"]
            x = daily[daily.group == group]
            if (
                len(x) != (1207 if i % 2 else 1213)
                or x.hits.sum() != r["hits"]
                or x.n.sum() != r["count"]
            ):
                raise ValueError(group)
            events, info = episodes(x)
            clusters.extend(dict(period=period, group=group, **v) for v in events)
            results.append(dict(period=period, name=name, active=int((x.n > 0).sum()), **r, **info))
    out = root / "discovery17"
    df = pd.DataFrame(results).sort_values(["group", "period"], ascending=[True, False])
    df.to_csv(out / "review.csv", index=False, encoding="utf-8-sig")
    events = pd.DataFrame(clusters)
    events.to_csv(out / "episodes.csv", index=False, encoding="utf-8-sig")
    fields = dict(
        group="编号",
        name="条件",
        period="区间",
        active="非空日",
        count="有效股票日",
        hits="命中",
        daily="日均精度",
        precision="汇总精度",
        coverage="漏选覆盖",
        lift="同日 Lift",
        clusters="行情段",
        left_days="剔除后天数",
        left_count="剩余样本",
        left_hits="剩余命中",
        left_daily="剩余日均精度",
    )

    def table(frame):
        f = frame[list(fields)].copy()
        for key in ["daily", "precision", "coverage", "left_daily"]:
            f[key] = f[key].map(lambda x: f"{x:.3%}" if pd.notna(x) else "—")
        return f.rename(columns=fields).to_html(
            index=False, float_format=lambda x: f"{x:.3f}", na_rep="—"
        )

    focus = ["E32", "E34", "F16", "F79", "J09"]
    passed = df[(df.daily >= 0.5) & (df.days >= 0.8) & (df.coverage >= 0.01)]
    html = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>N13 急跌与修复</title>
    <style>body{{font:15px system-ui;margin:3%;color:#142e44}}table{{border-collapse:collapse;font-size:13px}}td,th{{padding:6px;border:1px solid #dce6ed;text-align:right}}th{{position:sticky;top:0;background:#16526a;color:white}}tr:nth-child(even){{background:#edf5fa}}</style>
    <h1>N13｜急跌、市场修复与持续强势</h1>
    <p>两个区间各 253 行（含重复对照）。日均精度 ≥50%、非空日 ≥80%、七路漏选覆盖 ≥1% 同时达标的区间记录共 {len(passed)} 条。</p>
    <p>先按 T 收盘信息冻结，再排除七路各自前 100 的并集并关联有效 v2 标签。Top 100 在排除前计算。覆盖按各区间漏选目标股票日计。日均精度仅对非空日等权，汇总按样本加权。Lift 分母为同日七路外有效特征池等量随机期望命中。未模拟 B=500 替换。</p>
    <p>间隔超过五个交易日分段，剔除触发天数最多的一段，并列去最早。此为事后敏感性分析。两个区间均已查看，多轮筛选未经多重校正，无法证明前向精度。</p>
    <h2>重点复核</h2>{table(df[df.group.isin(focus)])}
    <h2>近期事件分段</h2>{events[(events.period == "2021–25") & events.group.isin(["E32", "E34", "F16", "J09"])].to_html(index=False, float_format=lambda x: f"{x:.4f}")}
    <h2>全量结果</h2>{table(df)}</html>"""
    (out / "review.html").write_text(html, encoding="utf-8")
    return df
