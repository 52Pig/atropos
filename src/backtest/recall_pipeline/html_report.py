"""Build versioned, self-contained HTML reports for research backtests."""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
from pathlib import Path
from urllib.parse import quote


def _read_json(path: Path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _read_nav(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _report_page(
    output_path: Path,
    *,
    title: str,
    subtitle: str,
    identity: dict,
    runs: dict,
    run_id: str,
    data_fingerprint: str,
    code_fingerprint: str,
) -> Path:
    payload = json.dumps(
        {
            "identity": identity,
            "runs": runs,
            "run_id": run_id,
            "data_fingerprint": data_fingerprint,
            "code_fingerprint": code_fingerprint,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        _REPORT_HTML.replace("__REPORT_DATA__", payload)
        .replace("__TITLE__", html.escape(title))
        .replace("__SUBTITLE__", html.escape(subtitle)),
        encoding="utf-8",
    )
    return output_path


def _version(value, status=None):
    if value:
        return str(value)
    return "exploratory" if status == "exploratory" else "unversioned"


def generate_stage1_reports(
    recall_dir: Path, run_id: str, data_fingerprint: str, code_fingerprint: str
):
    """Write a run index and one factor-version report per Stage 1 factor."""
    recall_dir = Path(recall_dir)
    catalog = _read_json(recall_dir / "factor_catalog.json")
    summary = _read_json(recall_dir / "backtest_summary.json")
    entries = []

    for factor in catalog:
        acceptance = factor.get("ic_acceptance", {})
        if not acceptance.get("input_available", factor.get("input_available", True)):
            continue
        factor_name = factor["name"]
        version = _version(factor.get("version"), factor.get("status"))
        factor_runs = {}
        for entry in summary:
            if entry.get("factor_name") != factor_name:
                continue
            side = "bottom" if entry["strategy"].endswith("_bottom") else "long"
            result_dir = recall_dir / "backtests" / factor_name / side
            factor_runs[side] = {
                "summary": _read_json(result_dir / "backtest.json"),
                "nav": _read_nav(result_dir / "nav.csv"),
            }
        if not factor_runs:
            continue

        safe_factor = quote(factor_name, safe="._-")
        safe_version = quote(version, safe="._-")
        relative_path = Path("reports") / "factors" / safe_factor / safe_version / "report.html"
        report_path = recall_dir / relative_path
        _report_page(
            report_path,
            title=f"{factor_name} 回测报告",
            subtitle=f"因子版本 {version} · {factor.get('status', 'exploratory')}",
            identity=factor,
            runs=factor_runs,
            run_id=run_id,
            data_fingerprint=data_fingerprint,
            code_fingerprint=code_fingerprint,
        )
        entries.append(
            {
                "name": factor_name,
                "version": version,
                "status": factor.get("status", "exploratory"),
                "run_id": run_id,
                "report": relative_path.as_posix(),
                "metrics": factor.get("metrics", {}),
                "ic_acceptance": factor.get("ic_acceptance", {}),
                "backtests": {side: value["summary"] for side, value in factor_runs.items()},
            }
        )

    entries.sort(key=_combined_report_sort_key)
    _write_index(
        recall_dir / "report.html",
        title="阶段一召回回测报告",
        subtitle=f"运行 {run_id} · {len(entries)} 个因子版本",
        stage="recall",
        entries=entries,
    )
    return [recall_dir / entry["report"] for entry in entries] + [recall_dir / "report.html"]


def generate_combined_stage1_index(target_recall_dir: Path, source_recall_dirs: list[Path]):
    """Write one overview linking factor-version reports from multiple Stage 1 runs."""
    target_recall_dir = Path(target_recall_dir).resolve()
    entries_by_name = {}
    source_run_ids = []

    for source_dir in source_recall_dirs:
        source_dir = Path(source_dir).resolve()
        manifest = _read_json(source_dir / "manifest.json")
        catalog = _read_json(source_dir / "factor_catalog.json")
        source_run_ids.append(manifest["run_id"])
        for factor in catalog:
            acceptance = factor.get("ic_acceptance", {})
            if not acceptance.get("input_available", True):
                continue
            version = _version(factor.get("version"), factor.get("status"))
            detail_path = (
                source_dir
                / "reports"
                / "factors"
                / quote(factor["name"], safe="._-")
                / quote(version, safe="._-")
                / "report.html"
            )
            if not detail_path.is_file():
                raise FileNotFoundError(f"Factor-version report is missing: {detail_path}")
            report_link = Path(os.path.relpath(detail_path, target_recall_dir)).as_posix()
            entry = {
                "name": factor["name"],
                "version": version,
                "status": factor.get("status", "exploratory"),
                "report": report_link,
                "run_id": manifest["run_id"],
                "ic_acceptance": factor.get("ic_acceptance", {}),
                "backtests": {
                    side: value["summary"] for side, value in factor.get("backtests", {}).items()
                },
            }
            # Later source runs contain refreshed versions of a factor. Since
            # unavailable-input entries are filtered above, the latest usable
            # version replaces older reports with the same factor name.
            entries_by_name[factor["name"]] = entry

    entries = list(entries_by_name.values())
    entries.sort(key=_combined_report_sort_key)

    _write_index(
        target_recall_dir / "report.html",
        title="召回策略回测总览",
        subtitle=f"{len(entries)} 个策略版本 · {len(source_run_ids)} 次运行",
        stage="recall",
        entries=entries,
    )
    return target_recall_dir / "report.html"


def _combined_report_sort_key(entry: dict):
    annual_return = entry.get("backtests", {}).get("long", {}).get("stats", {}).get("annual_return")
    has_valid_input = entry.get("ic_acceptance", {}).get("input_available") is not False
    return (
        not has_valid_input,
        annual_return is None,
        -float(annual_return) if annual_return is not None else 0.0,
        entry["name"],
        entry["run_id"],
    )


def generate_model_report(
    stage_dir: Path,
    *,
    stage: str,
    run_id: str,
    data_fingerprint: str,
    code_fingerprint: str,
    model: dict,
    backtest: dict,
):
    """Write a version-specific report for a ranking or allocation model."""
    stage_dir = Path(stage_dir)
    model_type = model.get("type", "model")
    version = _version(model.get("version"))
    role = "ranker" if stage == "rank" else "portfolio"
    result_dir = stage_dir / "backtest"
    if stage == "portfolio":
        result_dir = stage_dir / "backtest"
    runs = {
        "strategy": {
            "summary": backtest,
            "nav": _read_nav(result_dir / "nav.csv"),
        }
    }
    relative_path = (
        Path("reports")
        / role
        / quote(model_type, safe="._-")
        / quote(version, safe="._-")
        / "report.html"
    )
    report_path = stage_dir / relative_path
    _report_page(
        report_path,
        title=f"{stage} 回测报告",
        subtitle=f"模型 {model_type} · 版本 {version}",
        identity={**model, "name": model_type, "version": version, "role": role},
        runs=runs,
        run_id=run_id,
        data_fingerprint=data_fingerprint,
        code_fingerprint=code_fingerprint,
    )
    entry = {
        "name": model_type,
        "version": version,
        "status": role,
        "report": relative_path.as_posix(),
        "backtests": {"strategy": backtest},
    }
    _write_index(
        stage_dir / "report.html",
        title=f"{stage} 回测报告",
        subtitle=f"运行 {run_id} · {model_type} {version}",
        stage=stage,
        entries=[entry],
    )
    return [report_path, stage_dir / "report.html"]


def _write_index(path: Path, *, title: str, subtitle: str, stage: str, entries: list[dict]):
    rows = []
    for entry in entries:
        sides = entry.get("backtests", {})
        long_result = sides.get("long", sides.get("strategy", {}))
        stats = long_result.get("stats", {})
        acceptance = entry.get("ic_acceptance", {})
        acceptance_text = (
            f"{_number(acceptance.get('observed_mean_ic'))} / "
            f"{_number(acceptance.get('threshold'))}"
            if acceptance
            else "—"
        )
        if not acceptance.get("input_available", True):
            acceptance_status = "输入缺失"
        else:
            acceptance_status = "通过" if acceptance.get("passed") else "未达标"
        rows.append(
            "<tr>"
            f'<td><a href="{html.escape(entry["report"], quote=True)}">{html.escape(entry["name"])}</a></td>'
            f"<td>{html.escape(str(entry['version']))}</td>"
            f"<td>{html.escape(str(entry['status']))}</td>"
            f"<td>{html.escape(str(entry.get('run_id', '')))}</td>"
            f"<td>{_percent(stats.get('annual_return'))}</td>"
            f"<td>{_percent(stats.get('max_drawdown'), negative=True)}</td>"
            f"<td>{acceptance_status} ({acceptance_text})</td>"
            "</tr>"
        )
    document = _INDEX_HTML.replace("__TITLE__", html.escape(title)).replace(
        "__SUBTITLE__", html.escape(subtitle)
    )
    document = document.replace("__STAGE__", html.escape(stage)).replace(
        "__ROWS__", "".join(rows) or '<tr><td colspan="7">暂无回测结果</td></tr>'
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")


def _percent(value, negative=False):
    if value is None:
        return "—"
    value = float(value)
    return f"{-abs(value) if negative else value:.2%}"


def _number(value):
    return "—" if value is None else f"{float(value):.3f}"


_INDEX_HTML = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title><style>body{margin:0;background:#f3f6f7;color:#17212b;font:14px/1.5 "Segoe UI","Microsoft YaHei",sans-serif}main{max-width:1400px;margin:36px auto;padding:0 22px}header{border-bottom:1px solid #d9e0e5;padding-bottom:16px}h1{font-size:23px;margin:0 0 5px}.muted{color:#63717e}table{border-collapse:collapse;width:100%;margin-top:22px;background:#fff}th,td{padding:12px;text-align:left;border-bottom:1px solid #d9e0e5;font-variant-numeric:tabular-nums}th{font-size:12px;color:#63717e;background:#f8fafb}a{color:#167b69;text-decoration:none}a:hover{text-decoration:underline}</style><main><header><h1>__TITLE__</h1><div class="muted">__SUBTITLE__</div></header><table><thead><tr><th>策略 / 模型</th><th>版本</th><th>类型</th><th>运行 ID</th><th>年化收益</th><th>最大回撤</th><th>IC 门槛</th></tr></thead><tbody>__ROWS__</tbody></table><p class="muted">阶段：__STAGE__。详细报告包含沪深300对比、净值与回撤曲线、策略和基准风险收益指标。</p></main></html>"""


_REPORT_HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>
:root{--ink:#17212b;--muted:#63717e;--line:#d9e0e5;--paper:#fff;--bg:#f3f6f7;--green:#008a70;--red:#d14e48;--blue:#3275bd}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 "Segoe UI","Microsoft YaHei",sans-serif}main{max-width:1260px;margin:0 auto;padding:28px 24px 44px}header{display:flex;justify-content:space-between;gap:20px;border-bottom:1px solid var(--line);padding-bottom:20px}h1{font-size:24px;margin:0 0 6px}.muted,.subtitle{color:var(--muted)}.subtitle{margin:0}.period{text-align:right;color:var(--muted);white-space:nowrap}.toolbar{display:flex;align-items:center;gap:10px;margin:22px 0 14px}select{font:inherit;padding:8px 32px 8px 10px;border:1px solid #b9c5cc;border-radius:4px;background:white;color:var(--ink)}.tag{font-size:12px;color:#7a5710;background:#fff4d5;border:1px solid #eddda8;border-radius:3px;padding:4px 8px}.metrics{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));border-block:1px solid var(--line);background:var(--paper)}.metric{padding:15px 16px;border-right:1px solid var(--line)}.metric:last-child{border:0}.metric label{display:block;color:var(--muted);font-size:12px}.metric strong{display:block;margin-top:5px;font:600 20px/1.25 "Segoe UI",sans-serif;font-variant-numeric:tabular-nums}.positive{color:var(--green)}.negative{color:var(--red)}.section{margin-top:25px;background:var(--paper);border:1px solid var(--line);border-radius:5px;padding:18px}.chart-head{display:flex;justify-content:space-between;gap:15px;align-items:center}.chart-head h2,.section-title{font-size:16px;margin:0}.legend{display:flex;gap:18px;flex-wrap:wrap;color:var(--muted);font-size:12px}.legend span{display:flex;align-items:center;gap:6px}.swatch{width:15px;height:3px;display:inline-block}.chart-wrap{position:relative;height:390px;margin-top:12px}canvas{width:100%;height:100%;display:block}.tooltip{position:absolute;display:none;pointer-events:none;background:#17212b;color:white;padding:8px 10px;border-radius:3px;font-size:12px;white-space:nowrap;z-index:2}table{border-collapse:collapse;width:100%;background:var(--paper);font-variant-numeric:tabular-nums}th,td{text-align:right;padding:11px 12px;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}th{font-weight:600;color:var(--muted);font-size:12px;background:#f8fafb}.meta{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:16px;color:var(--muted);font-size:12px}.meta b{color:var(--ink);font-weight:600;display:block}.note{margin-top:15px;padding:11px 13px;border-left:3px solid #c28a18;background:#fffaf0;color:#604b1c}footer{margin-top:20px;border-top:1px solid var(--line);padding-top:14px;color:var(--muted);font-size:12px}@media(max-width:900px){.metrics{grid-template-columns:repeat(3,1fr)}.metric:nth-child(3){border-right:0}.metric:nth-child(-n+3){border-bottom:1px solid var(--line)}.meta{grid-template-columns:1fr 1fr}}@media(max-width:560px){main{padding:18px 12px 30px}header{display:block}h1{font-size:21px}.period{text-align:left;margin-top:10px}.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.metric:nth-child(odd){border-right:1px solid var(--line)}.metric:nth-child(even){border-right:0}.metric:nth-child(-n+4){border-bottom:1px solid var(--line)}.metric strong{font-size:18px}.section{padding:13px 10px}.chart-wrap{height:300px}.chart-head{align-items:flex-start;flex-direction:column}.meta{grid-template-columns:1fr}}
</style><style>.table-scroll{overflow-x:auto}.factor-table{min-width:1080px}</style></head><body><main>
<header><div><h1>__TITLE__</h1><p class="subtitle">__SUBTITLE__</p></div><div class="period" id="period"></div></header>
<div class="toolbar" id="toolbar"><label for="direction">组合</label><select id="direction"></select><span class="tag" id="identity"></span></div>
<section class="metrics" id="metrics"></section>
<section class="section"><div class="chart-head"><h2>净值与回撤</h2><div class="legend"><span><i class="swatch" style="background:var(--green)"></i>策略净值</span><span><i class="swatch" style="background:var(--blue)"></i>沪深300</span><span><i class="swatch" style="background:var(--red)"></i>策略回撤</span></div></div><div class="chart-wrap"><canvas id="chart"></canvas><div class="tooltip" id="tooltip"></div></div></section>
<section class="section"><h2 class="section-title">收益与风险指标</h2><table><thead><tr><th>指标</th><th>策略</th><th>沪深300</th></tr></thead><tbody id="comparison"></tbody></table></section>
<section class="section" id="factor-section"><h2 class="section-title">因子预测指标</h2><p class="muted">横截面 IC、RankIC 与分组未来收益按预测期统计，不是扣除交易成本后的组合收益。</p><div class="table-scroll"><table class="factor-table"><thead><tr><th>预测期</th><th>IC 均值</th><th>IC 标准差</th><th>ICIR</th><th>IC 胜率</th><th>RankIC 均值</th><th>RankICIR</th><th>RankIC 胜率</th><th>高分组均值</th><th>低分组均值</th><th>多空价差诊断</th><th>观测数</th></tr></thead><tbody id="factor-metrics"></tbody></table></div></section>
<div class="note">信号在收盘后生成，订单于下一交易日执行。未来收益只用于因子评价，不参与选股和持仓。估值字段在前一交易日收盘后取值。页面显示的净值、回撤和基准风险收益指标均使用本次回测的日净值序列计算。</div>
<div class="meta" id="metadata"></div><footer id="footer"></footer></main>
<script>
const DATA=__REPORT_DATA__;
const escapeHtml=value=>String(value).replace(/[&<>"']/g,char=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const pct=x=>x==null?'—':(100*x).toFixed(2)+'%';const num=x=>x==null?'—':Number(x).toFixed(2);
const labels={long:'多头高分组',bottom:'Bottom 低分组',strategy:'策略组合'};
function currentKey(){return document.getElementById('direction').value}function current(){return DATA.runs[currentKey()]}
function benchmarkStats(rows){const values=rows.map(r=>Number(r.benchmark_nav)).filter(Number.isFinite);if(values.length<2)return{};const returns=[];for(let i=1;i<values.length;i++)returns.push(values[i]/values[i-1]-1);const mean=returns.reduce((a,b)=>a+b,0)/returns.length;const vol=Math.sqrt(returns.reduce((sum,v)=>sum+(v-mean)**2,0)/returns.length)*Math.sqrt(252);let peak=values[0],mdd=0;for(const value of values){peak=Math.max(peak,value);mdd=Math.min(mdd,value/peak-1)}const annual=(values.at(-1)/values[0])**(252/returns.length)-1;return{total:values.at(-1)/values[0]-1,annual,vol,mdd,sharpe:vol?annual/vol:0}}
function renderMetrics(){const result=current().summary,s=result.stats||{},bm=benchmarkStats(current().nav),items=[['区间收益',s.total_return],['年化收益',s.annual_return],['最大回撤',-Math.abs(s.max_drawdown||0)],['年化波动',s.annual_volatility],['Sharpe',s.sharpe_ratio],['成交笔数',s.total_trades]];document.getElementById('metrics').innerHTML=items.map(([name,value],i)=>`<div class="metric"><label>${name}</label><strong class="${i<4?(i===2||Number(value)<0?'negative':'positive'):''}">${i===4?num(value):i===5?Number(value||0).toLocaleString():pct(value)}</strong></div>`).join('');const rows=current().nav;document.getElementById('period').textContent=`${result.start_date} 至 ${result.end_date} · ${result.sessions.toLocaleString()} 个交易日`;const b=[['区间收益',bm.total],['年化收益',bm.annual],['最大回撤',bm.mdd],['年化波动',bm.vol],['Sharpe',bm.sharpe]];const srows=[['区间收益',s.total_return],['年化收益',s.annual_return],['最大回撤',-Math.abs(s.max_drawdown||0)],['年化波动',s.annual_volatility],['Sharpe',s.sharpe_ratio]];document.getElementById('comparison').innerHTML=srows.map((row,i)=>`<tr><td>${row[0]}</td><td>${i===4?num(row[1]):pct(row[1])}</td><td>${i===4?num(b[i][1]):pct(b[i][1])}</td></tr>`).join('');}
function renderFactorMetrics(){const horizons=DATA.identity.metrics?.horizons,section=document.getElementById('factor-section');if(!horizons){section.style.display='none';return}const entries=Object.entries(horizons).sort((a,b)=>Number(a[0])-Number(b[0]));document.getElementById('factor-metrics').innerHTML=entries.map(([h,m])=>`<tr><td>${h} 日</td><td>${num(m.ic?.mean)}</td><td>${num(m.ic?.std)}</td><td>${num(m.ic?.icir)}</td><td>${pct(m.ic?.hit_rate)}</td><td>${num(m.rank_ic?.mean)}</td><td>${num(m.rank_ic?.icir)}</td><td>${pct(m.rank_ic?.hit_rate)}</td><td>${pct(m.long_top?.mean_forward_return)}</td><td>${pct(m.long_bottom?.mean_forward_return)}</td><td>${pct(m.long_short_spread_diagnostic?.mean_forward_spread)}</td><td>${m.ic?.observations??'—'}</td></tr>`).join('');}
function draw(){const canvas=document.getElementById('chart'),box=canvas.getBoundingClientRect(),ratio=window.devicePixelRatio||1;canvas.width=box.width*ratio;canvas.height=box.height*ratio;const c=canvas.getContext('2d');c.scale(ratio,ratio);const rows=current().nav,w=box.width,h=box.height,p={l:58,r:14,t:16,b:34},cw=w-p.l-p.r,ch=h-p.t-p.b;const series=[['nav','#008a70'],['benchmark_nav','#3275bd'],['drawdown','#d14e48']];let min=Infinity,max=-Infinity;for(const row of rows)for(const[key]of series){const value=Number(row[key]);if(Number.isFinite(value)){min=Math.min(min,value);max=Math.max(max,value)}}const pad=(max-min)*.08||.05;min-=pad;max+=pad;const x=i=>p.l+i*cw/(rows.length-1),y=v=>p.t+(max-v)*ch/(max-min);c.font='11px Segoe UI,sans-serif';c.fillStyle='#63717e';c.strokeStyle='#e3e8eb';for(let i=0;i<=5;i++){const value=min+(max-min)*i/5,yy=y(value);c.beginPath();c.moveTo(p.l,yy);c.lineTo(w-p.r,yy);c.stroke();c.textAlign='right';c.fillText(value.toFixed(2),p.l-8,yy+4)}for(let i=0;i<=4;i++){const idx=Math.round((rows.length-1)*i/4);c.textAlign=i===0?'left':i===4?'right':'center';c.fillText(rows[idx].date.slice(0,7),x(idx),h-9)}for(const[key,color]of series){c.beginPath();c.strokeStyle=color;c.lineWidth=key==='drawdown'?1.2:1.7;rows.forEach((row,i)=>{const value=Number(row[key]);if(!Number.isFinite(value))return;const xx=x(i),yy=y(value);if(i===0)c.moveTo(xx,yy);else c.lineTo(xx,yy)});c.stroke()}canvas._chart={rows,p,cw};}
function showTip(event){const canvas=document.getElementById('chart'),chart=canvas._chart,rect=canvas.getBoundingClientRect();if(!chart)return;const i=Math.max(0,Math.min(chart.rows.length-1,Math.round((event.clientX-rect.left-chart.p.l)/chart.cw*(chart.rows.length-1)))),r=chart.rows[i],tip=document.getElementById('tooltip');tip.innerHTML=`${r.date}<br>策略净值 ${num(r.nav)}<br>沪深300 ${num(r.benchmark_nav)}<br>策略回撤 ${pct(r.drawdown)}`;tip.style.display='block';tip.style.left=Math.min(event.clientX-rect.left+12,rect.width-145)+'px';tip.style.top=Math.max(4,event.clientY-rect.top-58)+'px';}
const keys=Object.keys(DATA.runs);const selector=document.getElementById('direction');selector.innerHTML=keys.map(key=>`<option value="${key}">${labels[key]||key}</option>`).join('');if(keys.length<2)document.getElementById('toolbar').style.display='none';selector.addEventListener('change',()=>{renderMetrics();draw()});document.getElementById('chart').addEventListener('mousemove',showTip);document.getElementById('chart').addEventListener('mouseleave',()=>document.getElementById('tooltip').style.display='none');window.addEventListener('resize',draw);renderMetrics();renderFactorMetrics();draw();const acceptance=DATA.identity.ic_acceptance||{};const missingFields=DATA.identity.missing_fields||[];const inputStatus=acceptance.input_available===false?`输入缺失 ${missingFields.join(', ')}`:(acceptance.passed?'通过':'未达标');document.getElementById('identity').textContent=`${DATA.identity.name||DATA.identity.type||''} · ${DATA.identity.version||'unversioned'} · ${DATA.identity.status||DATA.identity.role||''} · IC ${inputStatus} (${num(acceptance.observed_mean_ic)}/${num(acceptance.threshold)})`;document.getElementById('metadata').innerHTML=`<div><b>运行 ID</b>${escapeHtml(DATA.run_id)}</div><div><b>数据指纹</b>${escapeHtml(DATA.data_fingerprint.slice(0,20))}…</div><div><b>代码指纹</b>${escapeHtml(DATA.code_fingerprint.slice(0,20))}…</div><div><b>策略参数</b>${escapeHtml(JSON.stringify(DATA.identity.params||{}))}</div><div><b>依赖字段</b>${escapeHtml((DATA.identity.required_fields||[]).join(', ')||'无额外字段')}</div><div><b>字段来源</b>${escapeHtml(JSON.stringify(DATA.identity.input_sources||{}))}</div><div><b>缺失字段</b>${escapeHtml(missingFields.join(', ')||'无')}</div><div><b>可用时点</b>${escapeHtml(DATA.identity.fundamental_availability_lag||'—')}</div><div><b>IC 筛选</b>${acceptance.horizon||'—'} 日 · 阈值 ${num(acceptance.threshold)} · 实际 ${num(acceptance.observed_mean_ic)}</div><div><b>定义指纹</b>${escapeHtml(DATA.identity.definition_fingerprint||'—')}</div>`;document.getElementById('footer').textContent=`沪深300代码 000300 · 指数覆盖完整性由该阶段回测结果记录 · 运行版本 ${DATA.run_id}`;
</script></body></html>"""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate versioned HTML reports for recall results"
    )
    parser.add_argument("recall_dir", type=Path, help="Path containing factor_catalog.json")
    parser.add_argument("--run-id", default="manual", help="Run identifier recorded in the report")
    parser.add_argument("--data-fingerprint", default="unknown")
    parser.add_argument("--code-fingerprint", default="unknown")
    args = parser.parse_args()
    paths = generate_stage1_reports(
        args.recall_dir, args.run_id, args.data_fingerprint, args.code_fingerprint
    )
    print(paths[-1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
