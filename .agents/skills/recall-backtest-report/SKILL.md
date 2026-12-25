---
name: recall-backtest-report
description: 生成、检查 Atropos A 股召回策略的离线回测报告。用于新增召回通路、核对单路与多路 B=500 结果、评估随机扩容与满额替换或维护统一页面。
---

# 召回策略回测报告

从仓库根目录阅读 [评估标准](../../../docs/RECALL_EVALUATION.md)、[字段与分母](../../../docs/recall/REPORT_SCHEMA.md)。改动页面时核对 [界面规范](../../../docs/recall/REPORT_DESIGN.md)。

1. 先登记信号区间、基线、待测通路、顺序和种子。核对 Stage 1 已完成、各路交易日历一致、候选与标签指纹可追溯。只使用冻结名单，不用未来标签补位或选择名额。跨运行数据须先按项目标准验证对齐。
2. 调用统一生成器。以下 PowerShell 示例中 $run 是含 recall/manifest.json 的运行目录。替换基线和新增策略名称。复现旧实验时传原种子，新评估按项目默认值执行。

```powershell
.\.venv\Scripts\python.exe -m backtest.recall_pipeline.multi_route_metrics --run-root $run --output "$run/evaluations/recall_report.csv" --baseline-routes momentum_60_skip_1 intraday_price_elasticity_ols --added-routes r10_trend_band r10_trend_discount r10_discount_price_action --cap 500 --seed 20261219
```

3. 新的研究入口在候选冻结后调用同模块 compute，收录返回路径的同名 HTML、JSON、CSV。保留原有单路、增量和事件簇评估。禁止为各策略另写一套指标或页面。
4. 复核送评量、有效标签数、达标数、命中数、日均和微平均。检查共同满额日、随机命中与随机调整后 Recall 的区间及年度方向。两者冲突时同时列出，说明达标总数变化带来的权重差异。禁止仅凭扩容后 Recall 增长作准入判断。
5. 缺文件、缺字段或异常排除日先排查。核对五日相关性表中的全股票池和命中池两行，以及各路召回的 IC、RankIC、IR、有效日和收益诊断字段。标准数据集使用 ADV20 参考分数，命中池明确标为事后参考。按报告数据契约说明重叠标签、年化口径及 NA 原因。已用于筛选的区间标为研究样本。返回报告链接、限制和未完成验证。
6. 修改代码时运行 tests/test_multi_route_metrics.py 和 AGENTS.md 指定的检查，离线核验桌面和手机布局。
