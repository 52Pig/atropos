# 召回策略文档

**与融合层交接。** 2021–2025 年正式召回共 11 路，各路最多 150 只，去重合并上限 800 只。[N-26](multitimeframe_breakout_retest.md) 和 [N-27](n27_residual_reversal.md) 仅覆盖该区间，其中 N-27 每日最多 10 只。各路分别写入 `holdings/YYYYMMDD.csv`，保留路内名次和原始分数。F334 现有发布版固定使用原 10 路，输出上限 500 只。跨路去重、预算截断及输入目标股留存比例见[融合层设计](../recall_fusion/README.md)和[八项诊断](../recall_fusion/EXPERIMENTS.md)。

本目录用来沉淀召回策略定义与实验经验。横向比较先看[效果汇总](SUMMARY.md)，阅读特定策略时进入对应页面，评价口径看[统一实验口径](EVALUATION_METHOD.md)。

所有自然扩容评估必须包含等数量随机扩容对照，具体公式、区间和解释见项目级[召回效果考核](../RECALL_EVALUATION.md)。命中数口径与日等权 Recall 口径必须同时报告，若方向冲突，策略只能进入后续研究，不能直接正式准入。

## 召回源码入口

每路的信号计算、选股与并列规则尽量集中在一个 `src/recall/` 文件。日历、行情解析、冻结文件读写、基线复用及评价由公共模块负责。新策略不得要求先跑其他研究脚本，不能把旧实验的中间排名当行情输入。每日候选按路独立保存，评估时再按配置去重。

| 通路 | 唯一公式入口 |
|---|---|
| 60 日动量 | [recall_momentum.py](../../src/recall/recall_momentum.py) |
| 日内价格弹性 OLS | [recall_intraday_price_elasticity_ols.py](../../src/recall/recall_intraday_price_elasticity_ols.py) |
| R-10 多周期 | [recall_multi_period_discount.py](../../src/recall/recall_multi_period_discount.py) |
| R-22 F010、F008 | [recall_gp_daily_factor.py](../../src/recall/recall_gp_daily_factor.py)，两个 variant 分别出名单 |
| R-21 D | [recall_r21_same_month_limit_up.py](../../src/recall/recall_r21_same_month_limit_up.py)，事件和排序在同一文件，已发布回放仍校验冻结文件 |
| N-12 H1 | [recall_n12_h1_range_expansion.py](../../src/recall/recall_n12_h1_range_expansion.py)，历史和影子任务调用同一组函数 |
| N-13 Tail | [recall_n13_tail.py](../../src/recall/recall_n13_tail.py)，[独立版与原版的差异](n13_5258_tail.md)。v1 仅按原冻结排名回放，v2.0.1 已发布，从行情独立计算 |
| N-08 LightGBM | [独立推理脚本](../../src/recall/recall_n08_lightgbm.py)，[十特征版 1.1.0](n08_lightgbm_recall.md) 已发布为第九路，按年加载本地 Engine 和叶值表 |
| N-18 七日内均线新转多 | [独立选股脚本](../../src/recall/recall_n18_ma_alignment.py)，[0.1.0](n18_ma_alignment.md) 已撤下，仅供历史回放 |
| N-26 支撑双试探 | [独立选股脚本](../../src/recall/recall_multitimeframe_breakout_retest.py)，[0.3.6](multitimeframe_breakout_retest.md) 已发布 |
| N-27 持续缩量反转 | [独立选股脚本](../../src/recall/recall_n27_residual_reversal.py)，[0.3.0](n27_residual_reversal.md) 已发布 |

默认基线目录为 `output/recall_pipeline/baseline_catalog/2000_2025_top150/`，按 `routes/<通路名>/holdings/YYYYMMDD.csv` 读取。以发布配置为准，目录中仍有归档 N-18。N-26 和 N-27 各 1,212 份，原十路各 6,301 份独立日文件，共 63,010 份，覆盖 2000-01-04 至 2025-12-31。N-08 补入 16 个年度模型，保留原 2016–2025 名单。各年仅用对应年度模型。旧版核验见 `../2000_2025/coverage_10_routes.md`。空池保留表头。校验子区间时只检查范围内的文件哈希，仍检查清单总数。

## 召回策略需求池

跨期研究索引：[主线扩散与领先跟随](../recall_fusion/MARKET_CONTEXT.md)。沿用 R-09 研究时点题材成员，沿用 N-05 研究历史量价关系，分别与同行业 R-05 比较。先统计输入池外漏掉的目标股，再判断是否新增召回。仅改善已有候选次序的方案转融合或排序评估。

| 期次 | 研究方向 | 编号 |
|---|---|---|
| [一期](DEMAND_P1.md) | 从行情、成交、行业、基本面和事件提出假设 | R-01 至 R-24 |
| [二期](DEMAND_P2.md) | 股票关联关系挖掘 | R-24（已结题，严格时点复验未形成增量） |
| [三期](DEMAND_P3.md) | 从日频量价因子、历史达标事件和已有组合遗漏中寻找补充召回 | N-01 至 N-22，[N-15 至 N-22 独立通路与历史来源](hermes_pool_sources.md) 共 8 路已独立回测，N-18 已撤下，其余七路未发布，复用动量基线本地 PIT 日线及生效市值快照，2 条题材相关方案阻塞，[N-08 LightGBM 召回](n08_lightgbm_recall.md) 与 [N-14 遗传编程因子挖掘](n14_genetic_programming.md) 已分别完成八路历史回测，前者已发布为第九路，后者停止本版、未发布 |
| [四期](DEMAND_P4.md) | 研究达标路径、交易制度、跨市场信息与召回名额分配 | T-01 至 T-15 |
| [五期](DEMAND_P5.md) | 研究多路信号关系、状态变化、交易行为与组合决策 | F-01 至 F-13 |
| [六期](DEMAND_P6.md) | 复原用户分享的 A 股策略简称、定义和回测口径 | U-01 至 U-09 |

各期独立维护需求与进度，沿用同一套评估标准。进入实现前为策略编写独立设计文档。跨期复用已有需求时引用原编号，避免重复立项。

## 研究资料

[N13-5258 Tail 单路设计与七路、八路统一回测](n13_5258_tail.md)已正式发布为第八路，加入 N-08、N-26、N-27 后复用十一条独立名单。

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
| 隐性吸筹代理 R-02 | [设计与回测 v0.1.1](hidden_accumulation_proxy.md) | 结题归档，不上线、不继续微调 |
| 日内筹码交换 R-03 | [设计与回测](intraday_chip_exchange.md) | 结题归档，不上线、不继续微调 |
| 尾盘量价异动 R-11 | [设计与回测](tail_price_amount_anomaly.md) | 不上线，尾盘特征保留为后续排序研究素材 |
| R-02/R-03/R-11 综合评审 | [综合结项记录](intraday_activity_family_review.md) | 三路效果对比、随机扩容、收益诊断和处理决定 |
| 多周期折价共振 R-10 | [详细设计 v0.4.0](multi_period_technical_resonance.md) | `r10_trend_band` v0.4.0 已按用户决定发布；另外两路不建议上线，持续监控随机口径冲突 |
| 遗传规划日频因子 R-22 | [设计与评价](gp_daily_factors.md) | F010 百分位版和 F008 反向版按用户决定分别发布为 1.0.0；匹配覆盖与字段 PIT 契约仍需跟踪 |
| 龙虎榜、竞价与异动 R-15 | [详细设计 v0.3.1](leaderboard_auction_anomaly.md) | 第三轮研究设计有条件通过；策略未冻结；逐路数据审计中；未回测 |
| 成交集中度突变 R-20 | [设计与历史评价](intraday_amount_concentration.md) | 当前版本归档、暂停调参；相对等数量随机扩容未证明有优势，仅保留分层线索 |
| 日内价格弹性 R-18 | [设计与评价 v0.5.1](intraday_price_elasticity.md) | **已实现，已上线：`intraday_price_elasticity_ols` v1.0.0**；Pearson 保留探索，扩容精度低于动量基线 |
| 缩量止跌 `sell_pressure_decay` | [详细设计 v0.6](sell_pressure_decay.md) | 研究结题；当前系列暂停调参，不上线 |
| 放量承接 `sell_pressure_absorption` | [详细设计 v0.4](sell_pressure_absorption.md) | 研究结题；撤回 G11 保留建议，全系列暂停 |
| 日内波动率效应基础验证 R-17 | [设计、计算与评估结果](intraday_volatility_effect.md) | 历史探索完成，五路不准入上线；早盘下跌与 G0 作为同类候选 |
| 波动率扩张 R-19 | [设计与评价及 v0.3.0 评价](volatility_expansion.md) | `0.75` 昨日状态门槛冻结为优先灰度验证候选；等待独立样本外验证；其余 R-19 路由未发布 |
| R-23 均线收敛与价量双收敛 | [详细设计及历史评价](ma_convergence_factors.md) | 已停止，仅作排序研究素材 |
| R-21 去年同月涨停股票回捞 | [详细设计与发布记录 v0.4.0](same_month_limit_up_recall.md) | R21-D 已发布，2016–2020 独立验证和 2021–2025 修正规则复验完成；工作日影子快照任务运行中，历史供应商修订链仍未确认 |
| R-05 板块资金扩散 | [详细设计 v0.1.0](r05_industry_diffusion.md) | 结题归档；缺少行业成员加入/退出日、版本链和 first-seen，未评价效果 |
| R-06 业绩预期修复 | [详细设计 v0.1.0](r06_fundamental_recovery.md) | 数据阻塞；公告首次可见时间、修订链和累计字段拆分未闭合，未评价效果 |
| R-08 摘帽后重估 | [详细设计 v0.1.0](r08_post_st_revaluation.md) | 数据阻塞；ST 状态时间线、生效时间和重新戴帽记录缺失，未评价效果 |
| R-09 龙头同题材股票扩散 | [详细设计 v0.1.0](r09_leader_theme_diffusion.md) | 结题归档；历史题材成员、触发事件和版本链缺失，未评价效果 |
| R-13 题材热度轮动 | [详细设计 v0.1.0](r13_theme_heat_rotation.md) | 结题归档；完整题材宇宙、热度版本链和成员有效期缺失，未评价效果 |
| 市场恐慌错杀 R-07 | [设计、审计与评价 v0.2.1](market_panic_resilience.md) | 研究结题、全系列不上线；A 精度稀释，C 精度提高但没有有效多路增益 |
| 遗传规划日频横截面因子 R-22 | [设计与评价](gp_daily_factors.md)、[v0.3.0 确认与发布记录](gp_daily_factors_v0.3_design.md) | F010 百分位版和 F008 反向版已分别发布；匹配覆盖及生产字段 PIT 契约保留为跟踪事项 |

新策略进入开发前先查需求池和现有策略索引，避免重复定义。策略状态和结果以[效果汇总](SUMMARY.md)为准。

## 维护约定

1. `SUMMARY.md` 只放便于横向阅读的结果与状态，不复制策略公式。
2. 每个策略页面详细记录定义、输入、时点、数学计算、边界处理、源码和实验结果。
3. 更改公式、参数、股票池、标签、预算或数据版本时，创建新的实验记录并保留旧结论。
4. 所有日期型研究输入必须满足 point-in-time 可用性。未来收益只允许进入离线标签和评价代码。
5. 当前准入决定见[策略效果汇总](SUMMARY.md)。策略状态变化时同步更新汇总、策略详情和 changelog。

从项目文档索引的“召回策略”条目进入本目录。
### R-19 final status

Independent validation is complete. All volatility-expansion routes are closed and unpublished because the frozen candidate did not establish stable random-expansion superiority or positive candidate quality in 2016-2020.


| R-04 历史盘口流动性真空 | [详细设计 v0.1.0](r04_liquidity_vacuum.md) | **hold / data_blocked**；官方 Level-2 无跨交易日历史存储，本地无 2021–2025 十档归档 |
| R-12 新闻事件与关注度变化 | [详细设计 v0.1.1](r12_news_attention.md) | **hold / mapping_blocked**；可按 `published_at` 开发，稳定证券映射缺失，暂不冻结候选 |
| R-14 市值与估值错配 | [详细设计 v0.1.0](r14_valuation_mismatch.md) | **结题归档 / data_semantics_blocked**；交易日快照无法证明历史生效时间，未评价策略效果 |
