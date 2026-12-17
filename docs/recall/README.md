# 召回策略文档

本目录用来沉淀召回策略定义与实验经验。横向比较先看[效果汇总](SUMMARY.md)，阅读特定策略时进入对应页面，评价口径看[统一实验口径](EVALUATION_METHOD.md)。

所有自然扩容评估必须包含等数量随机扩容对照，具体公式、区间和解释见项目级[召回效果考核](../RECALL_EVALUATION.md)。自然扩容 Recall 增加但随机优势未为正时，不得据此认定策略有选股价值。

所有待研究和已提出的召回思路统一登记在[召回策略需求池](STRATEGY_DEMAND_POOL.md)。需求池用于管理假设、输入依赖和研究状态；进入实现前仍需为该策略编写独立设计文档。

三路策略的逐路独有命中、固定预算、区间估计和年度稳定性见[增量验证结果](INCREMENTAL_RESULTS_2021_2025.md)。

## 策略索引

参见[非动量研究数据核查与初筛](NON_TREND_DATA.md)。

| 策略 | 详细说明 |
|---|---|
| `float_activity` | [流通市值成交活跃度，探索](float_activity.md) |
| `cost_discount` | [收盘相对成交均价折价，探索](cost_discount.md) |
| `high_pe` | [高正市盈率，探索](high_pe.md) |
| `locked_momentum_60_20` | [一字大涨降权动量，探索](locked_momentum_60_20.md) |
| `range_momentum_60_20` | [长短期振幅与动量，探索](range_momentum_60_20.md) |
| `momentum_60_skip_1` | [60 日动量，跳过最近 1 日](momentum_60_skip_1.md) |
| `reversal_5` | [5 日反转](reversal_5.md) |
| `reversal_20` | [20 日反转](reversal_20.md) |
| `low_volatility_20` | [20 日低波动](low_volatility_20.md) |
| `low_turnover_20` | [20 日低成交量](low_turnover_20.md) |
| `illiquidity_20` | [20 日非流动性](illiquidity_20.md) |
| `rsi_reversal_14` | [14 日 RSI 反转](rsi_reversal_14.md) |
| `low_beta_60` | [60 日低 Beta](low_beta_60.md) |
| `small_size` | [小市值](small_size.md) |
| `value_bp` | [账面市值比 B/P](value_bp.md) |
| `value_ep_ttm` | [TTM 盈利收益率 E/P](value_ep_ttm.md) |

## 研究路线与设计

| 策略方向 | 设计文档 | 状态 |
|---|---|---|
| 成交集中度突变 R-20 | [设计与历史评价](intraday_amount_concentration.md) | 当前版本归档、暂停调参；相对等数量随机扩容未证明有优势，仅保留分层线索 |
| 缩量止跌 `sell_pressure_decay` | [详细设计 v0.6](sell_pressure_decay.md) | 研究结题；当前系列暂停调参，不上线 |
| 放量承接 `sell_pressure_absorption` | [详细设计 v0.4](sell_pressure_absorption.md) | 研究结题；撤回 G11 保留建议，全系列暂停 |
| 日内波动率效应基础验证 R-17 | [设计、计算与评估结果](intraday_volatility_effect.md) | 历史探索完成，五路不准入上线；早盘下跌与 G0 作为同类候选 |

新策略进入开发前先查需求池和现有策略索引，避免重复定义。策略状态和结果以[效果汇总](SUMMARY.md)为准。

## 维护约定

1. `SUMMARY.md` 只放便于横向阅读的结果与状态，不复制策略公式。
2. 每个策略页面详细记录定义、输入、时点、数学计算、边界处理、源码和实验结果。
3. 更改公式、参数、股票池、标签、预算或数据版本时，创建新的实验记录并保留旧结论。
4. 所有日期型研究输入必须满足 point-in-time 可用性。未来收益只允许进入离线标签和评价代码。
5. 当前准入决定见[策略效果汇总](SUMMARY.md)。策略状态变化时同步更新汇总、策略详情和 changelog。

从项目文档索引的“召回策略”条目进入本目录。
