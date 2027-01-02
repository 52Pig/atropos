"""Offline recall review. Every numeric column is part of the report contract."""

import json
from html import escape

MACRO = "evaluated_days:评价日 mean_sent:日均送评 mean_candidates:有效候选 mean_hits:命中 mean_precision:Precision% mean_recall:Recall% mean_f1:日均F1% harmonic_of_means:均值调和F1% mean_lift:Lift"
MICRO = "pool:评价池M targets:达标P candidates:候选N hits:命中H micro_precision:Precision% micro_recall:Recall% micro_f1:F1% micro_lift:Lift"
QUALITY = "precision_days:精度日 recall_days:召回日 empty_days:空池日 full_days:触顶日 truncated:累计截断 mean_fill:填充率% label_coverage:标签覆盖% mean_pool:日均M mean_targets:日均P"
RETURN = "mean_return_5d:候选5日% hit_mean_return_5d:recall_target=true候选五日% micro_hit_mean_return_5d:recall_target=true命中微平均5日% hit_return_observations:recall_target=true收益观测数 mean_pool_return:评价池5日% mean_excess_return:超额% median_return_5d:日均值中位% micro_return_5d:微平均% cumulative_equal_weight_return:累计诊断% max_drawdown:诊断回撤% return_observations:收益日 return_count:观测数"
NEW = "added:新增送评 random_sample_count:有效新增 unique_days:有效新增日 overlap:重复 overlap_hits:重复命中 new_hits:新增命中 unique_precision:独有精度% micro_unique_precision:微独有精度% unique_lift:独有Lift delta:ΔRecall~"
RANDOM = "random_days:评价日 random_expected_hits:期望命中 random_expected_recall_increment:期望增量~ random_excess_hits:命中优势 random_excess_recall:调整后增量~ random_expected_f1:随机扩容F1% random_f1_advantage:F1额外贡献~ rolling_windows:252日窗口 rolling_positive_hit_window_fraction:命中优势正窗口% rolling_positive_recall_window_fraction:Recall优势正窗口% positive:Recall正日 zero:零日 negative:Recall负日 joint_days:共同满额日"
FIXED = "added:进入 displaced:挤出 new_hits:进入命中 lost_hits:挤出命中 net_hits:净增命中 precision:Precision% recall:Recall% f1:F1% fixed_delta:ΔRecall~"
EXTERNAL = "version:版本 ic:IC icir:ICIR rank_ic:RankIC rank_icir:RankICIR ic_days:IC有效日 rank_ic_days:RankIC有效日 strategy_return_observations:策略收益有效日 annual_return:策略年化收益% max_drawdown:策略最大回撤% sharpe_ratio:策略Sharpe annual_volatility:策略年化波动%"
WINDOW = "random_excess_hits:命中优势 random_excess_recall:调整后增量~ random_f1_advantage:F1额外贡献~ fixed_delta:满额增量~"


def columns(spec):
    return [item.split(":") for item in spec.split()]


def require(row, fields):
    missing = set(fields) - row.keys()
    if missing:
        raise ValueError(f"Missing report fields {sorted(missing)}")


def validate(data):
    require(
        data,
        "schema_version run_id evaluation_id dataset_version period signal_days effective_days cap route_k baseline_routes added_routes merge bootstrap holdings_sha256 recall_manifest_sha256 dataset_manifest_sha256 quality combinations summaries comparisons annual external".split(),
    )
    require(data["quality"], "labels reasons excluded rejects na_reasons".split())
    if data["schema_version"] != 3 or data["dataset_version"] != "v2" or not data["run_id"]:
        raise ValueError("Invalid report identity")
    for field, spec in (
        ("summaries", MACRO + " " + MICRO + " " + QUALITY + " " + RETURN),
        ("annual", MACRO + " " + WINDOW),
        ("external", EXTERNAL),
        ("comparisons", NEW + " " + RANDOM),
    ):
        for row in data[field].values():
            require(row, [k for k, _ in columns(spec)])
    require(data["bootstrap"], ["seed", "block", "iterations"])
    if data["effective_days"] and not data["annual"]:
        raise ValueError("Missing annual rows")
    base = data["baseline_routes"]
    expected = {k for k, v in data["combinations"].items() if v[: len(base)] == base and v != base}
    if (
        not expected
        or (
            data.get("include_joint", True)
            and (base + data["added_routes"]) not in data["combinations"].values()
        )
        or any(
            base + [route] not in data["combinations"].values() for route in data["added_routes"]
        )
        or any([r] not in data["combinations"].values() for r in data["route_k"])
        or set(data["comparisons"]) != expected
        or data["combinations"].keys() != data["summaries"].keys()
        or set(data["external"])
        - {"standard_dataset", "standard_dataset_all", "standard_dataset_hits"}
        != set(data["route_k"])
    ):
        raise ValueError("Incomplete route coverage")
    for name, summary in data["summaries"].items():
        if not (
            summary["evaluated_days"] == data["effective_days"]
            and 0
            <= summary["hits"]
            <= summary["candidates"]
            <= summary["sent"]
            <= data["cap"] * data["effective_days"]
            and summary["hits"] <= summary["targets"] <= summary["pool"]
        ):
            raise ValueError(f"Inconsistent totals for {name}")
        for denom, key in (
            ("candidates", "micro_precision"),
            ("targets", "micro_recall"),
            ("precision_days", "mean_precision"),
            ("recall_days", "mean_recall"),
            ("return_count", "mean_return_5d"),
            ("hit_return_count", "hit_mean_return_5d"),
        ):
            if bool(summary[denom]) != (summary[key] is not None):
                raise ValueError(f"Inconsistent denominator for {name} {key}")
    for row in data["comparisons"].values():
        require(row, ["fixed", "windows", "weakest", "intervals"])
        require(row["fixed"], [k for k, _ in columns(FIXED)])
        for k in (
            "random_excess_hits",
            "random_excess_recall",
            "random_f1_advantage",
            "fixed_delta",
        ):
            require(row["intervals"][k], ["lower_95", "upper_95", "observations", "mean"])
        if len(row["windows"]) != max(0, data["effective_days"] - 251):
            raise ValueError("Incomplete rolling windows")
        for window in row["windows"]:
            require(
                window,
                "start end days positive observed fill random_excess_recall random_f1_advantage fixed_delta".split(),
            )


def fmt(value, unit=""):
    if value is None:
        return "NA"
    if unit == "%":
        return f"{value:.2%}"
    if unit == "~":
        return f"{100 * value:+.3f} pp"
    if isinstance(value, float) and 0 < abs(value) < 0.001:
        return f"{value:.5f}"
    if isinstance(value, float):
        return f"{value:,.3f}"
    return escape(str(value))


def name(key):
    if key == "standard_dataset":
        return "标准数据集"
    if key == "standard_dataset_all":
        return "标准数据集全股票池"
    if key == "standard_dataset_hits":
        return "标准数据集命中池"
    if key == "baseline_only":
        return "基线"
    if key == "all_routes":
        return "全部通路"
    return escape(key.replace("baseline_plus_", "基线 + ").replace("route_only_", "单路 · "))


def table(data, spec):
    fields = columns(spec)
    headers = "".join(f"<th><button>{label.rstrip('%~')}</button></th>" for _, label in fields)
    rows = []
    for key, row in data.items():
        cells = "".join(f"<td>{fmt(row[k], label[-1])}</td>" for k, label in fields)
        rows.append(f'<tr><th scope="row">{name(key)}</th>{cells}</tr>')
    return f'<div class="scroll" tabindex="0"><table><thead><tr><th><button>通路 / 组合</button></th>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def intervals(data):
    scale = max(
        [
            abs(x)
            for r in data.values()
            for x in r["intervals"]["random_excess_hits"].values()
            if x is not None and x != r["intervals"]["random_excess_hits"]["observations"]
        ]
        + [0.001]
    )
    out = []
    for key, row in data.items():
        ci = row["intervals"]["random_excess_hits"]
        lo, hi = ci["lower_95"], ci["upper_95"]
        if lo is None:
            desc = "NA · 不足 20 日"
            bar = ""
        else:
            desc = f"{lo:+.3f} 至 {hi:+.3f}"
            bar = f'<i style="left:{50 + 46 * lo / scale}%;width:{46 * (hi - lo) / scale}%"></i><b style="left:{50 + 46 * ci["mean"] / scale}%"></b>'
        out.append(
            f'<div class="band"><strong>{name(key)}</strong><div class="axis">{bar}</div><span>{fmt(ci["mean"])}　[{desc}]</span></div>'
        )
    return "".join(out)


def trend(row):
    if not row["weakest"]:
        return "NA · 不足 252 个有效日或无召回分母"
    w = row["weakest"]
    windows = row["windows"]
    scale = max([abs(x["random_excess_recall"] or 0) for x in windows] + [1e-9])
    dots = []
    for i, x in enumerate(windows):
        v = x["random_excess_recall"]
        if v is None:
            continue
        y = 60 - 55 * v / scale
        dots.append(
            f'<path d="M{(i + 0.5) * 900 / len(windows):.2f} 60 V{y:.2f}" stroke="{"#1269c7" if v >= 0 else "#bb5140"}"><title>{x["start"]} — {x["end"]} · {fmt(v, "~")}</title></path>'
        )
    return f"""最弱窗口　{w["start"]} — {w["end"]}　<strong>{fmt(w["random_excess_recall"], "~")}</strong>
    <svg viewBox="0 0 900 120" role="img" aria-label="252 日滚动随机调整后增量，中线为零" stroke-width="{max(1, 900 / len(windows))}">{"".join(dots)}<path d="M0 60H900" stroke="#76869a" stroke-width="1"/></svg>
    <small>{windows[0]["end"]}　→　{windows[-1]["end"]}　·　中线 0　·　上下界 ±{scale * 100:.3f} pp</small>"""


def _r22_sections(data):
    if not any(
        key in data
        for key in (
            "factor_diagnostics",
            "multiple_testing_exploratory",
            "f005",
            "research_limitations",
        )
    ):
        return "", ""

    diagnostics = data.get("factor_diagnostics", {})

    def fixed(value, digits):
        return f"{value:.{digits}f}" if value is not None else "NA"

    factor_rows = {
        route: {
            "observations": values.get("observations"),
            "ic_days": values.get("ic_days"),
            "rank_ic_days": values.get("rank_ic_days"),
            "ic": fixed(values.get("ic"), 4),
            "rank_ic": fixed(values.get("rank_ic"), 4),
            "icir": fixed(values.get("icir"), 3),
            "rank_icir": fixed(values.get("rank_icir"), 3),
        }
        for route, values in diagnostics.items()
    }
    factor_table = (
        table(
            factor_rows,
            "observations:有效股票日 ic_days:IC日 rank_ic_days:RankIC日 ic:IC rank_ic:RankIC icir:ICIR rank_icir:RankICIR",
        )
        if factor_rows
        else "NA · 未提供全池因子诊断"
    )

    correction = data.get("multiple_testing_exploratory", {})
    holm_rows = {}
    for metric, families in correction.get("results", {}).items():
        for family, routes in families.items():
            for route, values in routes.items():
                row_name = f"{metric} / {family} / {route}"
                holm_rows[row_name] = {
                    "p_one_sided": f"{values['p_one_sided']:.5f}",
                    "holm_adjusted_p": f"{values['holm_adjusted_p']:.5f}",
                }
    holm_table = (
        table(holm_rows, "p_one_sided:单侧p holm_adjusted_p:Holm校正p")
        if holm_rows
        else "NA · 未提供多重检验校正"
    )
    f005 = data.get("f005", {})
    f005_text = escape(str(f005.get("reason") or f005.get("status") or "NA"))
    limitations = data.get("research_limitations", [])
    limitation_html = "".join(f"<li>{escape(str(item))}</li>" for item in limitations)
    return (
        '<a href="#factor-review">因子诊断与校正</a>',
        f'<section id="factor-review"><h2>06　R-22 因子诊断与多重检验</h2>'
        f"<h3>全有效标签池逐日横截面 IC</h3>{factor_table}"
        f"<h3>等量随机优势的族内 Holm 校正</h3>{holm_table}"
        f"<h3>F005</h3><p>{f005_text}</p>"
        f"<h3>研究限制</h3><ul>{limitation_html}</ul></section>",
    )


def render(data):
    validate(data)
    rows = data["summaries"]
    comp = data["comparisons"]
    cap = data["cap"]
    meta = {
        k: v for k, v in data.items() if k not in ("annual", "external", "summaries", "comparisons")
    }
    period = data["period"]
    q = data["quality"]
    intro = f"{escape(period['start_date'])}　—　{escape(period['end_date'])}　 /　{data['effective_days']} 有效日 · {data['signal_days']} 信号日"
    baseline = next(iter(rows.values()))
    cards = []
    for key, row in comp.items():
        group = rows[key]
        ci = row["intervals"]["random_excess_hits"]
        verdict = (
            "样本不足"
            if ci["lower_95"] is None
            else "优于等量随机"
            if ci["lower_95"] > 0
            else "弱于等量随机"
            if ci["upper_95"] < 0
            else "未证明优于随机"
        )
        if (
            row["random_excess_recall"] is not None
            and row["random_excess_hits"] * row["random_excess_recall"] < 0
        ):
            verdict += " · 两项方向相反"
        metrics = ""
        for k, label in (
            ("mean_precision", "Precision"),
            ("mean_recall", "Recall"),
            ("mean_f1", "F1"),
            ("mean_fill", "容量使用"),
        ):
            v, b = group[k], baseline[k]
            change = fmt(v - b, "~") if v is not None and b is not None else "NA"
            metrics += f"<div>{label}<strong>{fmt(v, '%')}</strong><small>{change}</small></div>"
        f1_ci = row["intervals"]["random_f1_advantage"]
        f1_interval = (
            f"[{fmt(f1_ci['lower_95'], '~')}, {fmt(f1_ci['upper_95'], '~')}]"
            if f1_ci["lower_95"] is not None
            else "NA"
        )
        cards.append(
            f'<article><h3>{name(key)}</h3><mark>{verdict}</mark>　日均命中差 {fmt(row["random_excess_hits"])} 只　调整后 Recall {fmt(row["random_excess_recall"], "~")}<p>随机扩容 F1 {fmt(row["random_expected_f1"], "%")}　·　F1 额外贡献 {fmt(row["random_f1_advantage"], "~")}　95% CI {f1_interval}</p><div class="grid">{metrics}</div></article>'
        )
    years = table(data["annual"], MACRO + " " + WINDOW) if data["annual"] else "NA · 无有效日"
    stability = "".join(
        f"<details><summary>{name(k)} · 滚动 252 日</summary>{trend(v)}</details>"
        for k, v in comp.items()
    )
    limits = (
        "没有共同满额日，替换指标为 NA"
        if not any(r["joint_days"] for r in comp.values())
        else "仅统计双方都送满预算的交易日。无共同满额的组合为 NA"
    )
    warning = (
        "样本不完整，请先核查缺失日期"
        if not data["effective_days"] or set(q["excluded"].values()) - {"not_matured"}
        else "历史研究 · 未验证独立样本外表现"
    )
    cis = {
        k: {
            s + t: r["intervals"][s][t]
            for s in ("random_excess_recall", "random_f1_advantage", "fixed_delta")
            for t in ("lower_95", "upper_95", "observations")
        }
        for k, r in comp.items()
    }
    supplemental = ""
    if "top30" in data:
        supplemental = "<h3>新增通路前 30 名诊断（独立名单，不补位）</h3>" + table(
            data["top30"], MACRO
        )
        supplemental += "<h3>合并后实际新增与漏选找回</h3>" + table(
            comp,
            "uncapped_unique:截断前独有 net_hits:日均净增命中 residual_recall:找回漏选目标比例% unique_return_mean:新增五日微均值% unique_return_count:新增观测数 unique_hit_return_mean:新增命中五日微均值% unique_hit_return_count:新增命中观测数",
        )
    extra_nav, extra_sections = _r22_sections(data)
    research_notes = "".join(
        f'<p class="warning">{escape(note)}</p>' for note in data.get("research_notes", [])
    )
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>召回策略回测报告 · {escape(data["run_id"])}</title><style>{CSS}</style></head>
<body><header><div><b>◩　ATROPOS</b>　 /　 RECALL RESEARCH　 ·　 B={cap}</div></header>
<main><small>{intro}</small><h1>召回策略回测报告</h1>
<p>{escape(data["run_id"])}　·　v2 次日最高价至第 5 日收盘收益超过 3%</p>
<nav><a href="#compare">组合指标</a><a href="#extra">新增质量</a><a href="#capacity">容量与替换</a><a href="#years">稳定性</a><a href="#returns">收益与 IC</a><a href="#audit">数据审计</a>{extra_nav}</nav>
<p class="warning">{warning}。基线为 {escape(" + ".join(data["baseline_routes"]))}。下方变化相对基线，命中优势相对等量随机。单项优势不能直接决定上线。</p>
{research_notes}<div class="cards">{"".join(cards)}</div>
<section><h2>等量随机对照　<small>日均命中优势 · 只 / 日</small></h2>{intervals(comp)}
<p>竖线为零，圆点为均值，横线为 95% 区间。每日从基线以外的有效池按新增数量计算命中期望，不依赖一次随机抽样。</p></section>
<section id="compare"><h2>01　通路对比</h2><p>日均 F1 先逐日计算再平均。均值调和 F1 使用日均 Precision 和日均 Recall，供历史对照。点击表头可排序。NA 表示无有效观测或分母为零。</p>{table(rows, MACRO)}
<details><summary>微平均与累计分母</summary>{table(rows, MICRO)}<p>Precision = H/N　 Recall = H/P　 F1 = 2H/(N+P)　 Lift = Precision ÷ (P/M)</p></details></section>
<section id="extra"><h2>02　新增候选质量</h2>{table(comp, NEW)}{table(comp, RANDOM)}{supplemental}
<p>正、零、负按命中优势计日。随机 F1 保留未被挤出的基线候选，并用同样数量的随机候选替换实际新增名额，保证与 B={cap} 实际池具有相同有效候选数。区间采用 20 日移动区块重采样 2,000 次，少于 20 个观测时区间为 NA。pp 表示百分点。</p>
{table(cis, "random_excess_recallobservations:有效日 random_excess_recalllower_95:调整下界~ random_excess_recallupper_95:调整上界~ random_f1_advantageobservations:F1有效日 random_f1_advantagelower_95:F1额外贡献下界~ random_f1_advantageupper_95:F1额外贡献上界~ fixed_deltaobservations:满额有效日 fixed_deltalower_95:替换下界~ fixed_deltaupper_95:替换上界~")}</section>
<section id="capacity"><h2>03　容量与满额替换 · B={cap}</h2>{table(rows, QUALITY)}
<p>每路 Top{max(data["route_k"].values())}，按名次轮询去重后截断。送评数量按冻结名单统计，未满额保留空位。有效候选仅含标签有效的股票。</p>
<h3>{limits}</h3>{table({k: r["fixed"] for k, r in comp.items()}, FIXED)}</section>
<section id="years"><h2>04　年度与滚动稳定性</h2><input type="search" aria-label="筛选年度和策略" placeholder="筛选年份或策略…">{years}{stability}</section>
<section id="returns"><h2>05　收益诊断与独立回测</h2><p class="warning">未来五日标签存在重叠。每日候选平均收益连续复合可能接近 −100%，累计诊断收益与诊断回撤不能解释为可交易账户业绩。</p>
{table(rows, RETURN)}<h3>五日因子相关性与策略收益诊断</h3>{table(data["external"], EXTERNAL)}
<p>标准数据集全股票池包含当日全部有效评价股票，命中池仅含 recall_target=true 的股票。两行参考 IC 和 RankIC 使用截至信号日的 20 日平均成交额（ADV20）与五日收益计算。命中池按事后标签划分。各召回路由使用当日输出候选的分数。年化和回撤采用五日等权收益的日等效曲线，Sharpe 和波动率按 252/5 缩放。五日样本存在重叠，收益有效日按实际有收益的信号日计。</p></section>
{extra_sections}
<section id="audit"><h2>07　数据质量与复现</h2><p>标签状态　{escape(json.dumps(q["labels"], ensure_ascii=False))}　·　排除 {len(q["excluded"])} 日</p>
<h3>候选拒绝原因</h3><pre>{escape(json.dumps(q["rejects"], ensure_ascii=False, indent=2)) if q["rejects"] else "NA · 未提供拒绝明细"}</pre>
<details><summary>标签原因、排除日期、配置和指纹</summary><pre>{escape(json.dumps(meta, ensure_ascii=False, indent=2))}</pre></details></section>
</main><script>{JS}</script></body></html>"""


CSS = """
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#152841;font:14px/1.65 'Segoe UI','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
header{background:#102441;color:#bbd2ef;letter-spacing:1.5px;font-size:12px}header b{color:white;font-size:15px}
header div,main{max-width:1392px;margin:auto;padding:17px 4%}main{padding-top:32px;padding-bottom:70px;overflow-wrap:anywhere}
h1{font-size:32px;margin:5px 0}h2{margin:0 0 14px;font-size:19px}h3{font-size:15px;margin:0 0 12px}small,p{color:#536782}small{font-size:12px}p{margin:6px 0 14px}
nav{display:flex;gap:22px;overflow:auto;white-space:nowrap;padding:12px 0;border-block:1px solid #dae2ed;margin:20px 0}a,summary{color:#125aa8;text-decoration:none;font-weight:600}
section,article{background:white;border:1px solid #dde5ef;padding:22px;border-radius:12px;margin-top:16px;box-shadow:0 3px 6px #233c5b04;min-width:0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:0 16px}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:20px;color:#526580;font-size:13px}
.grid strong{display:block;color:#122947;font-size:24px;letter-spacing:-.5px}mark{background:#e7f0ff;color:#114e96;border-radius:4px;padding:4px 8px}
.warning{background:#fff7e5;color:#714b0d;border-left:3px solid #d39727;padding:10px 14px;margin-bottom:0}
.band{display:grid;grid-template-columns:32% 1fr 240px;align-items:center;gap:15px;padding:8px 0;font-size:13px}.axis{background:#edf3fa;position:relative;height:16px;border-radius:4px}
.axis:before,.axis i,.axis b{position:absolute;top:50%;transform:translateY(-50%);background:#246cc2;border-radius:4px;height:4px;min-width:1px}.axis:before{content:'';left:50%;height:25px;background:#8292a3}.axis b{height:11px;width:11px;margin-left:-5px;border:1px solid white;border-radius:50%}
.scroll{overflow:auto;max-height:520px;margin:14px 0}table{width:100%;border-spacing:0;white-space:nowrap;font-size:13px}td,th{padding:11px 12px;border-bottom:1px solid #e6ecf2;text-align:right}
th:first-child{text-align:left}thead th{background:#eef3f9;color:#445875;position:sticky;top:0}tbody tr:hover{background:#edf6ff}
input,button{font:inherit;color:inherit;border:none;background:transparent;padding:0}input{padding:8px 12px;border:1px solid #cad6e4;border-radius:6px;max-width:100%}
button,summary{cursor:pointer}button:hover,a:hover{text-decoration:underline}details{border-top:1px solid #e0e7ef;padding-top:14px;margin-top:14px}summary{margin-bottom:8px}pre{white-space:pre-wrap;font-size:12px}svg{width:100%;display:block}
@media(max-width:700px){.grid{grid-template-columns:1fr 1fr}.band{grid-template-columns:1fr;gap:8px}article,section{padding:15px}h1{font-size:24px}main{padding:16px 3%}nav{gap:16px}}
"""
JS = """
document.querySelectorAll('table').forEach(t=>{
 const body=t.tBodies[0];
 t.querySelectorAll('button').forEach((b,i)=>b.onclick=()=>{
 const dir=b.dataset.dir==='1'?-1:1;
 b.dataset.dir=dir;
 const get=r=>r.cells[i].textContent.replaceAll(',','');
 [...body.rows].sort((a,c)=>dir*(i?(parseFloat(get(a))||0)-(parseFloat(get(c))||0):get(a).localeCompare(get(c)))).forEach(r=>body.append(r));
 });
});
document.querySelector('input').oninput=e=>document.querySelectorAll('#years tbody tr').forEach(r=>r.hidden=!r.cells[0].textContent.toLowerCase().includes(e.target.value.toLowerCase()));
"""
