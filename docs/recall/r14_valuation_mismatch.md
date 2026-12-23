# R-14 市值与估值错配详细设计 v0.1.0

## 评审状态

| 项目 | 当前状态 |
|---|---|
| 设计版本 | 0.1.0，已冻结为评审稿 |
| 研究阶段 | R14-A/B 仅进入无标签 PIT 审计准备，未实现、未生成候选、未读取 v2 标签。R14-C 继续等待财务 PIT 审计 |
| 研究阶段 | 仅允许无标签 PIT 审计，未实现、未生成候选、未读取 v2 标签 |
| 主版本 | R14-A 规模/流动性调整后的估值残差 |
| 对照版本 | R14-B 原始估值、R14-C 财务质量确认 |
| 合并上限 | 按统一标准去重，最多 B=500 |
| 当前阻塞 | Eastmoney 2020–2025 历史估值含 PB、PE 和市值，但 observed_at 在数据生成期，供应商修订链未验证。项目 PIT 快照没有 PB，财务版本链未闭合 |
| 当前阻塞 | 已有 PIT 快照含流通市值和 TTM PE，但 PB、财务版本链和供应商修订链尚未完成审计 |

## 1. 可证伪假设

市场给予的估值相对于股票规模、成交活跃度和波动率出现异常折价，可能代表尚未被当前召回池捕捉的重估候选。若该信号只是小市值、低 PE、低换手或低波动的重复，控制和匹配后不应保留独立增量。

该策略研究估值错配，不把低估值直接解释为基本面改善，也不把财务质量或估值倍数当成未来标签。

## 2. PIT 输入和可用时间

### 2.1 必需字段

| 输入 | 字段 | 可用契约 |
|---|---|---|
| pit_valuation | symbol, effective_date, float_market_cap, total_market_cap, pe_ttm, pb_mrq, source_date, source_fingerprint | 每个字段必须有 effective_date 和来源快照；收盘后字段按下一交易日可用 |
| daily_ohlcv | open, high, low, close, volume, amount, adj_factor | 用于价格、活跃度和波动率诊断，按 T 日可用 |
| financial_facts（R14-C） | report_period, announce_date, first_seen_at, revision_id, roe_ttm, operating_cashflow_ttm, net_profit_ttm | 只有公告和首次可见时间都可重放时才可使用 |
| security_reference | listed_at, delisted_at, status | T 日有效身份和上市年龄 |
| trading_calendar | trade_date, is_open | effective_date 对齐 |

项目当前 pit_valuation_2021_2025/fundamentals 由 T 日前一交易日快照生成，包含 market_cap、total_market_cap 和 pe_ratio。该 manifest 明确标注供应商历史修订链未验证。PB 来自独立历史参考源时，必须同时绑定该源的分区 manifest，不能静默混用当前 PB。

### 2.2 时间边界

信号日 T 只能读取 effective_date <= T 的估值字段。任何 source_date=T 但规则标记为下一交易日可用的字段不得用于 T。财务事实必须满足 first_seen_at <= T 14:56:59，公告日期不能替代首次可见时间。

若同一证券同一 effective_date 有多个版本，选择在 T 之前最后一次可用的版本，并记录 revision_id。无法确定版本顺序时记 unknown_revision，不构造该证券日。

## 3. 预处理

只使用正的、有限的 float_market_cap。对 pe_ttm 和 pb_mrq 只保留正值，负值、零值和无穷值记为估值缺失，不填零。

每个交易日横截面先按 1% 和 99% 分位数 winsorize，再使用样本标准差 ddof=1 标准化。有效证券少于 100 只，或者某个必需字段有效率低于 70% 时，当天主版本记为 valuation_universe_insufficient，不补位。

定义：

EP_i = 1 / PE_i，BP_i = 1 / PB_i

value_i = 0.5 z(EP_i) + 0.5 z(BP_i)

size_i = z(-log(float_market_cap_i))

activity_i = z(log(1 + amount_i / float_market_cap_i))

volatility_i = z(Std20(r_i))

20 日波动率只使用 T 及以前的有效收盘收益，窗口不足 15 个交易日记缺失。

## 4. 候选版本

### R14-A 主版本：规模/流动性调整后的估值残差

在每个 T 日有效横截面上拟合：

value_i = alpha + beta_1 z(log(float_market_cap_i)) + beta_2 activity_i + beta_3 volatility_i + epsilon_i

要求有效样本至少 300 只，且设计矩阵秩满。主分数为 score_A = epsilon_i。

分数越高表示相对于规模、成交活跃度和波动率更便宜。按 score_A 降序取 Top100。横截面回归只使用 T 日有效输入，不使用未来收益或未来股票数量。

### R14-B 对照：原始估值

score_B = value_i

只按 value_i 降序取 Top100。它用于判断 R14-A 的残差调整是否真的减少小市值、低流动性和低波动风格，不能用标签后选择主版本。

### R14-C 对照：财务质量确认

在 R14-A 有效候选中，要求财务事实满足 PIT 首次可见时间契约，并定义：

quality_i = z(ROE_TTM,i) + z(clip(CFO_TTM,i / abs(NI_TTM,i), -5, 5))

score_C = score_A + 0.5 quality_i

ROE、现金流和净利润必须来自同一报告版本链，累计值拆分规则在无标签审计前冻结。若财务版本链未通过审计，R14-C 记为不可计算，不用当前财报值填补。

财务补数以巨潮资讯及交易所公告原件为时间和修订证据，以通达信及 Tushare 核对结构化数值。首次公开、历史接收和回抓时间分别记录。参见[财务 PIT 数据源核验](FINANCIAL_PIT_SOURCE_AUDIT.md)。

### 4.1 已有因子对照

必须与 small_size、value_bp、value_ep_ttm、low_turnover_20 和 low_volatility_20 报告重合率、独有候选和匹配后的增量。R14-B 不是 value_bp 或 value_ep_ttm 的改名，R14-A 的核心可证伪点是规模/活跃度/波动率调整后的估值残差。

## 5. 股票池和缺失规则

只使用 T 日可交易、上市满 20 个交易日、身份可映射且不在退市处理状态的证券。证券日发生以下情况时拒绝：

- float_market_cap 缺失、非正或版本未知；
- pe_ttm 或 pb_mrq 缺失、非正或来源时点不明；
- 20 日波动率窗口不足；
- 同日估值和行情证券代码无法一一映射；
- effective_date 晚于 T；
- 财务版本链缺少 first_seen_at 或 revision_id（仅影响 R14-C）。

每日 manifest 记录每个字段的覆盖、拒绝原因、有效股票数、截面标准化参数、回归样本数和回归设计矩阵秩。覆盖率低于 90% 时匹配和增量结论记为 not_determined_low_coverage。

## 6. 输出和 manifest

候选文件固定字段：

signal_date, symbol, route, score, value_score, ep, bp, float_market_cap, activity, volatility, regression_residual, quality_score, source_effective_date, revision_id, rejection_reason, source_fingerprint

manifest 必须绑定估值分区、历史 PB 分区、财务事实分区（若使用）、行情输入、交易日历、代码 commit、设计版本、winsorize 分位数、标准化参数、回归字段、有效覆盖和拒绝计数。

## 7. 无标签 PIT 审计

在候选生成前完成：

1. 2020–2025 每个交易日的 float_market_cap、PE、PB 覆盖率和有效证券分母；
2. effective_date 与 source_date 的滞后关系；
3. PB 历史参考快照的版本、证券映射和缺口；
4. 价格复权、成交额单位和 market_cap 单位核验；
5. 财务报告的 announce_date、first_seen_at、revision_id、累计值拆分和修订链；
6. 现有 value_bp、value_ep_ttm、small_size 输入与 R14 输入的重合；
7. 当日回归分母、极端值、回归秩和残差稳定性；
8. 删除最大回归杠杆点后的残差排序稳定性；
9. provider revision history 和不可变快照重放。

目前已有估值快照可以支持 R14-A/R14-B 的无标签字段覆盖审计，但 provider revision history 未验证，PB 和 R14-C 财务版本链仍不完整。因此 R14 设计可以提交评审，但候选实现和标签回测必须等待 PIT 审计通过。

## 8. 评价计划与准入门槛

审计通过并冻结 manifest 后，按统一 v2 评价：

- R14-A/B/C 单路 Precision、Recall、F1、Lift、覆盖率和有效分母；
- 加入正式召回基线后的自然扩容，去重上限 B=500；
- 独有候选 Precision、Lift、日均新增命中；
- 等数量随机命中、Recall、F1 优势及 95% 区间；
- 年度、252 日滚动窗口和固定预算（仅共同满额时）；
- 与 small_size、value_bp、value_ep_ttm、低换手和低波动匹配后的独立增量；
- recall_target=true 候选五日收益及有效观测数。

预登记建议门槛为日均新增有效命中至少 1 只、合并 Precision 下降不超过 0.2 pp、随机命中/Recall/F1 优势区间下限均大于零、匹配覆盖率至少 90%，并通过删除最大杠杆点和独立样本外验证。R14-C 不能因为财务质量版本链缺失而用 R14-A 结果替代。

## 9. 研究边界

R-14 研究估值错配的召回增量，不把 IC、分组收益、年化收益或账户回撤当作召回准入证据。现有 valuation 快照只证明可生成研究输入，不证明供应商历史修订链已闭合。R14 在 PIT 审计通过前保持 audit_pending，不实现候选、不读取标签、不回测。

## 10. 本地可开发性审计结论

Eastmoney historical_reference 覆盖 2020–2025 共 1,455 个日分区和 6,909,292 条证券日记录，包含 PB、PE、总市值和流通市值字段。正 PB 记录 6,874,904 条，正 PE 记录 5,515,457 条，流通市值字段记录 6,909,292 条。

### 2026-12-23 数据复核

按现有目录重新扫描 `D:/tool/dataset/source_data/eastmoney/historical_reference`。2021–2025 共 1,212 个日分区、6,002,175 条证券日记录。流通市值字段 6,002,175 条有效，PB 正值 6,002,175 条，PE 正值 5,972,563 条。字段覆盖足以开展 R14-A/B 的无标签公式和分母审计，且已有 `secu_code`、交易日和来源分区可用于证券映射。

但分区样例的 `observed_at` 仍为 2026-11-23，manifest 仍未证明供应商历史修订链，`provider_revision_history_verified=false`。因此这些字段可以进入开发适配和无标签覆盖检查，不能直接作为已通过 PIT 的正式生产输入。

R14-C 复核 `D:/tool/dataset/source_data/tdx/financial_facts_pit/manifest.json`，确认 39 个报告期、184,691 条记录，公告日期补充 1 条、仍缺 72 条。QMT 下载补足了结构化报告数值，但没有提供全市场逐版本首次可用时间、同日多报告保留规则和完整更正/重述链。R14-C 继续保持财务版本审计状态，不使用当前回填值替代历史版本。

这些分区的 observed_at 位于 2026 年的数据生成期，provider revision history 未验证。项目现有 PIT valuation 快照只有 market_cap 和 pe_ratio，没有 PB。因此 R14-A/B 可以进入字段适配、公式实现和无标签覆盖审计，但在修订链确认前不能冻结正式生产候选或读取标签。R14-C 继续等待财务 first_seen、公告版本链、累计值拆分和修订关系审计。

**本轮实现与审计结果**　无标签审计模块位于 `src/backtest/recall_pipeline/r14_valuation_audit.py`，不读取未来标签、不生成候选。2021–2025 扫描 1,212 个日分区、6,002,175 条证券日记录。流通市值和总市值非空覆盖均为 100%，PB 非空覆盖 100%、正值 5,972,563 条，PE 非空覆盖 100%、正值 4,753,920 条。产物位于 `output/recall_pipeline/r14_valuation/label_free_audit_2021_2025/manifest.json`，状态为 `hold_pit_audit_pending`。字段覆盖通过不等于供应商修订链通过，本轮不冻结候选、不运行 v2 回测。

## 结题决定

R-14 统一结题归档。现有 `historical_reference` 的日期是交易日快照日期，项目代码可以按前一交易日读取，但来源没有提供 PB、PE、市值的历史生效时间、发布版本或修订链。无法证明历史信号使用的是当时可得版本，不能满足严格 PIT 回测要求。R14-A/B/C 均不生成候选、不读取 v2 标签、不运行正式回测。该结论是数据语义阻塞，不是策略效果失败。

2026-12-23 已运行可复现的无标签覆盖审计 `python -m backtest.recall_pipeline.r14_valuation_audit`，产物位于 `output/recall_pipeline/r14_valuation/label_free_audit_2021_2025/manifest.json`。审计覆盖 1,212 个日分区、6,002,175 条证券日记录。流通市值和总市值字段非空率均为 100%，PB 正值记录为 5,972,563 条，PE 正值记录为 4,753,920 条。审计明确 `labels_read=false`、`candidates_generated=false`，状态仍为 `hold_pit_audit_pending`。

