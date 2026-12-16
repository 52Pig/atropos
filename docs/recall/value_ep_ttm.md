# `value_ep_ttm`：TTM 盈利收益率 E/P

## 一句话说明

读取市盈率 PE TTM 的倒数。正 PE 越小，盈利收益率越高，价值方向得分越高。

## 研究假设

相对于价格，过去 12 个月盈利越高的股票可能估值更便宜。TTM 汇总四个季度的滚动盈利，比单季值平滑，但它仍是基本面慢变量，不必然能识别五日内快速上涨股票。

## 输入与可用时点

流水线字段 `pe_ratio` 对应 PIT 分钟分区 `post_close.pe_ttm`。基本面文件采用下一观察交易日可用规则，信号日期只能使用已到可用日的快照。PIT 输入 manifest 纳入运行指纹。

## 计算步骤

当 `PE_TTM_i(t)>0` 时：

\[
score_i(t)=E/P_i(t)=\frac{1}{PE\_TTM_i(t)}
\]

PE=20 时 E/P=0.05；PE=10 时 E/P=0.10，后者盈利收益率更高，所以分数更大。亏损公司常出现非正或无效 PE，这些值不做倒数，不参与排名。有效值经公共横截面缩尾和标准化后按高分优先。

## 预热、缺失和异常处理

字段不存在、不可用日尚未到达、PE 非正或非有限时，因子分数缺失。不得使用未来报告数据填补。TTM 字段的 PIT 快照必须根据数据文件的实际字段和 available date 理解，不能仅凭 `post_close` 名称推断可用时间。

## 本次实测

2021–2025、标签 v1、最多 Top100：Precision 18.07%，Recall 1.63%，Lift 0.78，rank_target 覆盖 0.52%，候选超额收益 -0.15%。独立高分 20% 账户年化 +10.06%，最大回撤 -20.65%，Sharpe +0.48。

当前准入状态：**淘汰当前版本**，依据 2026-12-16 的最新策略准入决定。历史 v1 输入可用性和短期召回效果作为经验保留。

## 实现入口

- 输入来源：`src/backtest/recall_pipeline/pipeline.py` 字段声明中的 `post_close.pe_ttm`
- 策略接口：[`recall_value_ep.py`](../../src/recall/recall_value_ep.py)
- 时点保护：[`point_in_time.py`](../../src/backtest/recall_pipeline/point_in_time.py)
