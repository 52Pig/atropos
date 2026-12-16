# `value_bp`：账面市值比 B/P

## 一句话说明

读取市净率 PB 的倒数。正 PB 越小，B/P 越大，股票按价值方向得到越高分。

## 研究假设

相同盈利能力下，账面净资产相对市值越高可能代表估值越便宜。该指标是价值风格信号，不一定适用于预测未来 5 日绝对上涨超过 3%。

## 输入与可用时点

字段 `pb_ratio` 对应 Eastmoney `historical_reference` PIT 快照中的 `pb_mrq`（最近报告期市净率）。使用信号日之前最近一个已观察交易日快照，避免使用当天收盘才发布的字段。该来源 manifest 被纳入运行输入指纹。

## 计算步骤

当 `PB_i(t)>0` 时：

\[
score_i(t)=B/P_i(t)=\frac{1}{PB_i(t)}
\]

例如 PB=2，分数为 0.5；PB=1，分数为 1，后者价值分更高。PB 非正时不求倒数而标为无效。有效原始分数经过当日横截面缩尾和 z-score，再按高分排序。

## 预热、缺失和异常处理

缺少可用历史快照、PB 非正或非有限时，该股票当日没有有效分数，不填零。PB MRQ 的财务数据有效时点必须由源快照的日期和字段定义确认；不可按报告期结束日简单认定当时已知。

## 本次实测

2021–2025、标签 v1、最多 Top100：Precision 17.78%，Recall 1.45%，Lift 0.70，rank_target 覆盖 0.79%，候选超额收益 +0.05%。独立高分 20% 账户年化 +16.25%，最大回撤 -24.19%，Sharpe +0.74。

当前准入状态：**淘汰当前版本**，依据 2026-12-16 的最新策略准入决定。历史 v1 结果显示输入可用不等于短期召回有效。

## 实现入口

- 输入来源：`src/backtest/recall_pipeline/pipeline.py` 字段声明，`historical_reference` 下 `pb_mrq`
- 策略接口：[`recall_value_bp.py`](../../src/recall/recall_value_bp.py)
- 时点保护：[`point_in_time.py`](../../src/backtest/recall_pipeline/point_in_time.py)
