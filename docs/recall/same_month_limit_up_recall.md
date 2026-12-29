# R-21 去年同月涨停股票回捞详细设计 v0.4.0

2000 年的 239 个信号日使用 BaoStock 1999 年不复权日线重建上年事件。按上市日核对 816 只相关股票的交易日，排除上市前五个交易日、ST、停牌和零成交，按当日 preclose 和涨停价舍入规则得到 1,964 次封板。信号日只用当日及此前已知的名称和行情判断资格，排序仍按上一年排除同月后的次数、最近日期、代码。每日 100 只，共 23,900 股次。日线无法验证每个事件日是否有至少 100 条分钟记录，也无法证明历史首次接收时间和修订链。严格分钟口径的研究应从 2001 年开始。来源与文件指纹见 R-21 目录的 `warmup_1999.json`。

**状态：** R21-D v0.4.0 已按用户决定设置为 published，并加入正式召回示例配置。Stage 1 适配器读取经过 SHA-256 校验的当日候选文件，依赖工作日影子候选任务先运行。2026-12-22 快照证明当天采集文件在候选生成前已落盘；历史供应商修订链仍未确认。

**研究问题：** 股票在上一自然年同一月份出现封板涨停后，当前年份同月是否存在重复关注效应。该假设只研究月份重复性，不把历史涨停解释为当前月必然上涨，也不等同于新闻、题材或资金流信号。

## 1. 时间边界与事件定义

信号日为 T，当前年份为 Y、月份为 M。候选资格只读取 `(Y-1, M, 1)` 至 `(Y-1, M, 月末)` 的完整历史事件集合。当前年份同月 T 之前发生的涨停不进入本路由。信号在 T 收盘后形成，最早 T+1 执行。

主事件 `closed_limit_up` 由分钟行情合成。日线前收取上一交易日未复权有效收盘价，板块由证券代码识别，比例调用项目 `execution.market_rules.price_limit_ratio`，按日期适用规则。科创板 20%；创业板 2020-08-24 前 10%、之后 20%；北交所 2021-11-15 前 10%、之后 30%；主板 10%。T 日 PIT ST 状态为真时整日排除为 trigger，不计算 ST 专属比例。上市后前五个交易日排除以覆盖 IPO 特殊涨跌幅阶段；复牌首日按当日板块比例。派生价格采用人民币分为最小单位、decimal half-up 舍入。

这里的 PIT 含义是：T 日收盘后生成信号，只使用截至 T 收盘已完成的 T 日分钟记录、上一交易日收盘、T 日前的证券身份/上市日期和 T 日 PIT ST 状态。规则版本 `board_ratio_v2` 在运行前冻结，不从未来标签或未来状态回填。分钟与状态转换输入的文件快照用 SHA-256 指纹固定。历史数据 manifest 明确记录供应商修订历史尚未验证，因而可复现数据集快照不等于供应商首次可用时间证明。板块按证券代码分类，不依赖历史行业成员表。板块规则、上市日期、ST 状态或前收缺失时，该证券日为不可判定，不记作未涨停。

最高价触及但收盘未封住只记录为独立诊断 `touched_limit_up`，不得混入主事件。无法取得上一交易日收盘或板块规则时记 `unknown_limit_rule`，不当作未涨停。若分钟数据只包含部分交易时段，不能据此断言当日未封板，须标记 `incomplete_minute_day`。

## 2. 候选版本

| 版本 | 规则 | 目的 |
|---|---|---|
| R21-A 同月频次主路 | 上一年同月 `closed_limit_up=true` 的股票，按涨停次数降序、最近涨停日期降序、六位证券代码升序 | 检验同月历史事件频次与重复关注 |
| R21-B 同月出现对照 | 上一年同月至少一次封板涨停，按最近涨停日期降序、证券代码升序 | 检验频次排序是否提供额外信息 |
| R21-C other_months 对照 | 上一年其他 11 个月出现过封板涨停的股票，不排除同时出现在 same_month；按其他 11 个月事件次数和最近事件排序 | 对比同月事件与一般历史涨停活跃度，允许集合重合并报告重合率 |
| R21-D trailing_12m_excluding_same_month 对照 | 同一组其他 11 个月事件，但排除上一年同月也出现过封板涨停的证券；按其他 11 个月事件次数和最近事件排序 | 构造与 same_month 互斥的季节性对照 |

R21-C/D 只作为预登记对照，不根据标签选择是否纳入主报告。连续多日封板形成事件簇，主排序仍按实际封板日次数，同时报告按事件簇去重后的次数作为稳定性诊断。

当前 T 日股票池使用项目现有的 PIT 证券身份和可交易股票池。历史退市股票只有在 T 日身份映射和股票池有效时参与。停牌日不生成当日候选，但复牌首日不做额外涨跌幅处理。每路最多 Top100，不补位，同分按六位证券代码升序。

## 3. 评价设计

正式基线固定为 `momentum_60_skip_1`、`intraday_price_elasticity_ols`、`r10_trend_band`、`r22_v03_f010_percentile` 和 `r22_v03_f008_reverse`。使用共享 `recall_target/v2`，每路 K=100，自然扩容 B=500。

每个版本报告单路和合并池 Precision、Recall、F1、Lift、候选数、空池日、可评价分母、独有候选 Precision、五日收益诊断、等量随机扩容命中/Recall/F1 优势及区间、年度与 252 日滚动稳定性。另报告：

- same_month、other_months 和排除同月的 11 个月对照覆盖率；
- 每月独立候选数、重复率、首次命中率和事件簇集中度；
- 主事件与 `touched_limit_up` 的差异；
- 按上一年同月涨停次数、其他月份次数和股票板块分层的结果；
- 与当月动量、R-10、R-09/R-13 题材路由的候选重合；
- 逐月剔除检验和删除贡献最大事件簇后的稳定性。

自然扩容以随机命中、Recall 和 F1 优势为主要终点，使用连续 20 个交易日 moving-block bootstrap、2,000 次、种子 `20261216`。R21 四个版本与本期其他已登记版本共同构成多重检验族，具体 pooled Holm 范围在读取标签前写入运行 manifest。

## 4. 当前数据判断与无标签审计

- `source_data/quant_data/point-in-time` 有 2021–2025 分钟行情，分钟记录可用于重建日收盘和最高价。内嵌 `stk_limit` 为 `deferred_performance` 不影响按本设计的板块比例派生事件。
- `source_data/tdx/price_limits` 只有 2026 年近期文件，属于非必需对照数据，不构成 R-21 阻塞。
- 静态板块分类和上市日期从项目现有证券基础资料读取并固定快照指纹；规则比例由 `board_ratio_v1` 明确给定，不依赖官方逐日限价历史表。
- 本次已经解除“缺官方限价表”的设计阻塞。2021–2025 分钟分区覆盖、上一交易日收盘、板块映射、上市日期和分钟日完整性仍需无标签覆盖审计，审计前不声称数据覆盖已通过。

R-21 当前状态为 `published_forward_shadow_running_historical_revision_chain_unverified`。R21-D v0.4.0 已按用户决定发布，Stage 1 适配器依赖工作日影子任务生成的当日候选并验证其哈希。历史供应商首次可用时间及修订链尚未确认，详见第 9 至 11 节。

## 5. 解除阻塞条件

本次已完成 2021–2025 分钟派生日线、上一交易日收盘、板块映射、上市日期和分钟完整性检查。每个派生日保存了分钟转换 manifest、板块规则版本、比例和舍入方式。正式准入前需完成未参与策略筛选的独立区间验证，并复核生产数据契约。

## 6. 实现契约

本节冻结实现接口，不代表数据闸门已经通过。实现必须复用项目现有的 PIT 日线适配、证券身份、交易日历和候选输出 schema，不直接读取原始路径中的未来字段。

### 6.1 输入表

| 输入 | 必需字段 | 时间要求 |
|---|---|---|
| `daily_ohlcv` | `trade_date`, `security_id`, `code`, `pre_close`, `close`, `high`, `volume`, `amount`, `adjustment_weight` | 价格和成交字段在该交易日可用，代码保留六位前导零 |
| `minute_ohlcv` | `trade_date`, `security_id`, `code`, `minute_timestamp`, `open`, `high`, `low`, `close`, `volume`, `amount` | 只用当日已完成分钟；覆盖是否足以判断收盘封板须单独审计 |
| `security_reference` | `security_id`, `code`, `listed_at`, `delisted_at` | 上市/退市日期来自冻结的证券基础资料快照；板块按代码和交易日规则版本推导 |
| `security_status_daily` | `trade_date`, `security_id`, `is_st` | T 日 PIT 风险状态；为真时排除 trigger，不计算 ST 专属涨跌幅 |
| `trading_calendar` | `trade_date`, `is_open` | 月份窗口按自然月边界，事件日只取开市日 |

每日 `pre_close` 从上一交易日有效未复权收盘派生。日期规则由 `board_ratio_v2` 调用 `execution.market_rules.price_limit_ratio`。不读取 `stk_limit`，也不需要逐日限价表或 first-seen 限价字段。

### 6.2 事件判定

对证券 i 和交易日 d，先检查交易日、板块、上市状态、上一交易日收盘和分钟覆盖有效。设板块涨停比例为 `r(board)`，最小价格单位为 0.01 元：

```text
r(board) = 0.10 for main board
          = 0.20 for STAR or ChiNext
          = 0.30 for Beijing Stock Exchange
limit_up_price(i,d) = Decimal(pre_close(i,d) * (1 + r(board))).quantize(0.01, ROUND_HALF_UP)
closed_limit_up(i,d) = close(i,d) >= limit_up_price(i,d)
```

`close` 和 `high` 均由 T 日有效分钟记录重建，与 `pre_close` 使用同一未复权价格基准。若 `high >= limit_up_price` 且 `close < limit_up_price`，记录 `touched_limit_up=true`，但 `closed_limit_up=false`。T 日 PIT ST 状态为真时事件排除。上市后前五个交易日排除；复牌首日按当日板块比例。若上市日期、ST 状态、板块规则、前收或分钟日覆盖不足，事件状态为 `unknown`，不得当作未涨停。

事件表固定字段如下：

```text
trade_date,security_id,code,closed_limit_up,touched_limit_up,event_status,board,limit_up_ratio,limit_up_price,pre_close,close,high,source_type,rule_version,minute_source_fingerprint,board_source_fingerprint,reason_code
```

`source_type` 固定为 `minute_derived_board_rule`，`rule_version` 固定为 `board_ratio_v2`。所有价格为人民币元，前收及分钟 OHLC 均为未复权口径。

### 6.3 信号日算法

对每个信号日 T：

1. 由交易日历确定 `Y=year(T)`、`M=month(T)` 和上一年同月自然日期区间。
2. 从事件表筛选上一年同月 `[Y-1-M-01, Y-1-M-month_end]` 的 `closed_limit_up=true` 事件，按 `security_id` 聚合 `limit_up_count` 和 `last_limit_up_date`。
3. 为 R21-C 取上一年其他 11 个自然月事件，不排除同月集合中的证券。为 R21-D 取同一其他 11 个月事件，再排除上一年同月出现过封板涨停的证券。报告 C 与 A 的候选重合率及 D 的互斥性。
4. 与 T 日项目股票池按 `security_id` 连接，过滤未上市、已退市、停牌和身份映射失败的证券。ST 不作为过滤条件，也不进入涨停规则计算。
5. 按登记版本的排序键排序，取前 100 只，不补位。同分按六位证券代码升序。
6. 输出候选和来源事件明细。任何版本在事件集合为空时输出空池记录和 `empty_event_window`，不得从其他版本补位。

排序键固定为：

```text
R21-A: (-limit_up_count, -last_limit_up_date, code)
R21-B: (-last_limit_up_date, code)
R21-C: (-other_month_limit_up_count, -other_month_last_limit_up_date, code)
R21-D: (-other_month_limit_up_count, -other_month_last_limit_up_date, code)
```

### 6.4 输出 schema

候选文件沿用项目 `holdings` schema，并增加以下 R-21 来源字段：

```text
signal_date,security_id,code,route,score,rank,side,source_event_count,source_last_event_date,source_month_scope,source_event_cluster_count,limit_rule_sources,eligibility_status,rejection_reason
```

`side` 固定为 `long`。`score` 只用于稳定排序，R21-A/B/C/D 的排序指标分别写入 `source_event_count` 和 `source_last_event_date`，不能把不同版本混写成一个分数。`limit_rule_sources` 保存事件来源类型集合和指纹摘要。

### 6.5 Manifest 和拒绝原因

每次生成必须写入 `manifest.json`，至少包含：设计版本、route 版本、基线路线、K、B、交易日区间、交易日历指纹、分钟行情快照指纹、证券上市资料快照指纹、ST 状态文件指纹、规则版本及其生效日期、价格基准、tick 舍入方式、代码 commit、有效日数、空池日数和拒绝计数。规则版本是代码/配置版本，不是供应商逐日涨停数据的 first-seen 版本。

拒绝原因固定枚举：

```text
missing_previous_close
unknown_board
unknown_listing_date
first_listing_day_excluded
incomplete_minute_day
minute_source_missing
unknown_security_status
unknown_board_rule
invalid_price
not_in_signal_universe
suspended_on_signal_date
not_listed_on_signal_date
delisted_before_signal_date
empty_event_window
```

### 6.6 确定性测试

在接入真实行情前，必须使用合成数据覆盖：

- 主板 10%、科创板 20%、创业板 20%、北交所 30% 及最小价格单位舍入；
- ST 涨幅未达到普通板块比例时不产生 trigger，且算法不读取 ST 状态字段；
- 上市首日排除，复牌首日按普通板块比例判断；
- 收盘封板、最高价触板但收盘未封、低于涨停价三种事件；
- 缺少前收、分钟源文件、上市日期或板块映射，以及分钟覆盖不完整；
- 上一年同月与其他月份集合重叠排除；
- 2 月月末、闰年、自然月首尾和跨年信号日；
- 重复事件、连续封板事件簇、退市后代码不可回填和同分代码排序；
- 空事件窗口、超过 100 只候选和少于 100 只候选不补位。

数据契约通过前可以实现上述纯函数、schema 校验和合成测试，但不得生成真实历史候选、读取 v2 标签或运行 R-21 回测。

## 7. 2021–2025 统一评估结果

本次使用项目 `daily_market` 分钟派生转换产物生成候选，并在候选冻结后读取 `recall_target/v2`。共有 1,207 个成熟评价日。当前 checkout 可重放的基线为 `momentum_60_skip_1`、`intraday_price_elasticity_ols` 和 `r10_trend_band`，R-22 两路候选文件不在本次运行输入中，因此以下结果不能替代正式五路基线复核。

| 组合 | 日均送评 | Precision | Recall | F1 | 候选五日平均收益 |
|---|---:|---:|---:|---:|---:|
| 三路基线 | 264.76 | 16.620% | 7.238% | 9.154% | -3.618% |
| 基线 + R21-A 同月频次 | 358.06 | 16.384% | 9.183% | 10.570% | -3.140% |
| 基线 + R21-B 同月出现 | 358.32 | 16.340% | 9.187% | 10.565% | -3.123% |
| 基线 + R21-C other_months | 356.01 | 16.511% | 9.241% | 10.636% | -3.188% |
| 基线 + R21-D 排除同月对照 | 356.57 | 16.531% | 9.279% | 10.668% | -3.155% |

相对等数量随机扩容的命中优势、Recall 优势和 F1 优势区间均为正。R21-A 的命中优势为 `+0.705` 只/日，95% 区间 `[+0.241, +1.195]`；R21-C 为 `+1.110` 只/日，区间 `[+0.593, +1.733]`；R21-D 为 `+1.218` 只/日，区间 `[+0.644, +1.889]`。R21-A 的随机 Recall 优势为 `+0.139 pp`，区间 `[+0.057, +0.228]`。R21-D 的随机 Recall 优势为 `+0.245 pp`，区间 `[+0.148, +0.361]`。四路结果均使用 20 日 moving-block bootstrap、2,000 次重采样和种子 `20261216`。

结果文件为：

- `output/recall_pipeline/r21_same_month_limit_up/runs/r21_2021_2025_daily/r21_multi_route.html`
- `output/recall_pipeline/r21_same_month_limit_up/runs/r21_2021_2025_daily/r21_multi_route.json`
- `output/recall_pipeline/r21_same_month_limit_up/runs/r21_2021_2025_daily/evaluations/228862111d30a298/summary.json`

该结果支持继续保留 R21 研究，不足以在缺少 R-22 候选输入、生产字段契约和独立样本外复核时直接批准上线。候选五日收益、累计诊断收益和诊断回撤均是重叠标签诊断，不是账户年化收益或实际交易回撤。

## 8. 五路基线确认与处理决定

随后使用动量、R-18 OLS、R-10、R-22 F010 百分位版和 R-22 F008 反向版五路正式基线，在 B=500、1,207 个成熟评价日上复核 R21-C/D。统一报告为 `D:/tool/pycharm_workspace/atropos/output/recall_pipeline/r21_five_route_confirmation/five_route_review_mature/r21_cd_on_five_route_baseline.html`，对应 JSON 与输入指纹保存在同一目录。

| 组合 | 日均候选 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| 五路基线 | 414.45 | 17.07% | 11.25% | 12.16% |
| 五路基线 + R21-C | 490.10 | 16.91% | 12.98% | 13.10% |
| 五路基线 + R21-D | 491.44 | 16.92% | 13.01% | 13.12% |

R21-D 平均每日新增约 86 只候选，新增候选精度约 16.18%。相对等数量随机扩容，平均每日多命中约 1.14 只，95% 区间为 `[+0.58, +1.79]` 只；随机 Recall 优势为 `+0.221 pp`，随机 F1 优势为 `+0.118 pp`，两者区间下限均为正。五个年度的随机命中优势均为正。

R21-C 与 R21-D 不得同时加入。两路同时加入时随机 F1 优势为负且区间跨零，不能作为组合发布方案。R21-D 的候选五日平均收益约为 `-3.01%`，低于评价池约 `-1.72%`。252 日滚动窗口中，R21-D 的最差随机 F1 优势约为 `-0.035 pp`。因此 R21-D 只进入独立样本外验证，不直接进入生产召回池。五路基线使用的 2021–2025 区间已经参与策略筛选，不能称为独立样本外证据。

## 9. 2016—2020 独立区间完整流水线复验

2026-12-22 按修正后的候选生成器重建 R21-D，并在同一轮评估中使用正式五路基线：`momentum_60_skip_1`、`intraday_price_elasticity_ols`、`r10_trend_band`、`r22_v03_f010_percentile`、`r22_v03_f008_reverse`。候选生成先于 v2 标签读取，完整流水线覆盖 2016-01-04 至 2020-12-31 的 1,218 个成熟信号日。新生成的 Stage 1 manifest 在候选文件落盘时一并记录输入、规则、上市日期、ST 状态和输出指纹。

本次修正包括调用日期化涨跌幅规则，创业板 2020-08-24 前使用 10%、之后使用 20%，北交所 2021-11-15 前使用 10%、之后使用 30%；上市后前五个交易日不产生事件；按 T 日 PIT 名称/状态排除 ST 事件，不计算 ST 专属限价。分钟行情、前收和规则使用一致未复权价格基准。

| 五路组合 | 日均候选 | Precision | Recall | F1 | 全候选五日平均收益 | recall_target=true 候选五日平均收益 | 命中收益观测数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 五路基线 | 408.50 | 16.38% | 16.35% | 13.98% | -2.684% | 8.02% | 81,528 |
| 五路基线 + R21-D | 483.51 | 16.43% | 19.08% | 15.07% | -2.573% | 7.93% | 96,760 |

上表中的命中目标候选五日平均收益按交易日等权平均，五路基线为 8.02%（81,528 个有效命中收益观测），加入 R21-D 后为 7.93%（96,760 个观测）。对应的全命中集合微平均分别为 8.29% 和 8.15%。新增字段只描述 recall_target=true 候选的收益幅度，不替代既有全候选五日收益。

R21-D 日均增加约 82.64 个独有候选和 13.71 个目标命中。等量随机扩容命中优势为 `+1.778` 只/日，95% 区间 `[+1.123, +2.482]`；随机 Recall 优势为 `+0.452 pp`，95% 区间 `[+0.259, +0.670]`；随机 F1 优势为 `+0.272 pp`，95% 区间 `[+0.125, +0.432]`。候选五日平均收益仍低于评价池约 0.87 pp，收益字段仅作重叠标签诊断。

B=500 固定预算替换结果记为不可判定，因为五路基线未填满 500 只。自然扩容后 699 个交易日超过 500 只并发生截断，因此不将未填满的基线伪装成满额固定预算对照。自然扩容结果显示日均候选从 408.50 增至 483.51，Precision 提升约 0.044 pp、Recall 提升约 2.730 pp、F1 提升约 1.091 pp。

本次复验产物位于 `output/recall_pipeline/r21_revalidation_2016_2020_v2/pipeline_replay_v2/`：

- 统一 HTML 报告：`multi_route.html`
- 统一机器可读结果：`multi_route.json`
- 等量随机及固定预算报告：`incremental/6de9c9442e413f8c/report.html`
- 逐日随机对照：`incremental/6de9c9442e413f8c/natural_increment_daily.csv`
- 重建候选及完整 Stage 1 manifest：`candidate_generation/recall/manifest.json`

完整流水线复验已解决此前漏掉目标交易日和候选后补 manifest 的问题。统一 HTML 报告的收益诊断表明确展示 recall_target=true 候选五日平均收益及有效观测数。R21-D v0.4.0 已按用户决定设为 published。历史分钟与状态数据快照有哈希和可重放路径，但现有资料没有供应商首次可用时间及历史修订链证明，因此历史回测不能证明生产当时可得性。前瞻影子任务已记录本地数据采集与快照证据，需继续按日积累。

前瞻影子观察使用原始 PIT 分钟输入模式，要求 `--start` 与 `--end` 为同一信号日，并传入 `--shadow-snapshot-root`、`--input-available-at` 和 `--availability-evidence`。若分钟分区在历史根目录外，可通过 `--current-partition` 显式加入。候选生成前将不可覆盖地复制当日原始分钟分区、PIT 状态表、交易日历和上市参考文件，校验复制前后 SHA-256 一致，并写入可用时间证据、快照捕获时间、路径、大小和哈希。候选生成从该快照中的当日分区及依赖文件读取，并把快照 manifest 纳入 Stage 1 manifest。可用时间证据来源必须准确标注，不能把本地文件修改时间称为供应商首次可用时间。历史数据修订链仍未确认，前瞻观察不会补成历史 PIT 证明。

#### 2026-12-22 首次前瞻影子观察

当天 TDX 分钟任务日志记录 5,582 只股票分钟数据已下载并写入。输入文件修改时间记录为 2026-12-22 19:40:02（UTC+8），快照捕获时间为 20:58:04，候选生成时间为 21:00:53。manifest 将可用时间证据标为 `local_file_mtime`，没有标作供应商接收时间。不可变快照包含 454 个输入文件，含当日分钟分区、PIT 名称状态、交易日历及 451 个上市参考文件，各文件均保存 SHA-256。

R21-D 当日生成 100 只候选，其他月份对照 100 只，同月频次与同月出现版本各 100 只。未读取未来标签，也未计算当日绩效或判定策略有效性。Windows 计划任务 Atropos R21 Forward Shadow 已登记为每个工作日 22:15（Asia/Shanghai）执行，最长 4 小时，忽略重叠实例，任务状态为 Ready。本次是单日候选前瞻观察记录，后续交易日继续按同一契约追加独立快照。

- Stage 1 manifest：`output/recall_pipeline/r21_shadow/continuous/runs/20261222_141503Z/recall/manifest.json`
- 原始输入快照：`output/recall_pipeline/r21_shadow/continuous/snapshots/20261222_141503Z/2026-12-22/`
- R21-D 当日候选：`output/recall_pipeline/r21_shadow/continuous/runs/20261222_141503Z/recall/holdings/r21_other_months_excluding_same_month/20261222.csv`

手动复跑命令：

```powershell
.\.venv\Scripts\python.exe -m backtest.recall_pipeline.r21_shadow `
  --input-root D:\tool\dataset\source_data\quant_data\point-in-time `
  --current-partition-root D:\tool\dataset\quant_data `
  --references-root D:\tool\dataset\source_data\tushare\minute_history_dependencies `
  --source-status output\recall_pipeline\pit_momentum_2021_2025\point_in_time_status.csv `
  --calendar D:\tool\dataset\index_data\tdx\index_daily\000300_SH.jsonl.gz `
  --output-root output\recall_pipeline\r21_shadow\continuous
```


## 11. 发布配置与运行顺序

正式配置条目为 `r21_other_months_excluding_same_month`，版本 `0.4.0`，状态 `published`。Stage 1 使用 `recall_r21_same_month_limit_up` 适配器从 `candidate_runs_roots` 查找当日完整候选 manifest，校验 R21-D CSV 的 SHA-256 后返回分数。找不到当日完整候选或指纹不一致时会报错，避免把缺输入日静默写成空候选。

示例及本地配置包含两个候选来源：2021—2025 全期修正规则候选 `output/recall_pipeline/r21_revalidation_2021_2025_v04/candidate_generation` 与前瞻影子 run 根 `output/recall_pipeline/r21_shadow/continuous/runs`。工作日 Windows 计划任务 `Atropos R21 Forward Shadow` 在 22:15（Asia/Shanghai）运行 R-21 候选生成，快照保存于 `output/recall_pipeline/r21_shadow/continuous/snapshots/`，Stage 1 适配器读取 `output/recall_pipeline/r21_shadow/continuous/runs/`。计划任务用 easy_tdx Python 环境运行 Atropos 包，单实例，最长 4 小时。未开市日由沪深300交易日历识别并跳过。Stage 1 正式配置需在影子候选生成完成后启动。

配置发布是用户批准的召回准入状态。现有历史数据的供应商首次可用时间和修订链仍无证据，不能用当前保存的影子快照回溯证明早年数据当时可得。每个前瞻日的输入快照、采集日志、文件修改时间和哈希独立保存。

## 10. 2021—2025 修正规则历史复验

2026-12-22 使用 R-21 v0.4.0 修正规则重建 2021—2025 候选，并与五路正式基线及 v2 标签重新对齐。该分析是历史复验，不是前瞻影子观察。五路基线和 R21-D 在 1,207 个共同成熟信号日上评估，日期范围为 2021-01-04 至 2025-12-24。较 2025-12-31 更晚日期未进入共同样本，因为 R-22 确认期候选没有对应文件。

| 组合 | 日均候选 | Precision | Recall | 日均 F1 | 全候选五日平均收益 | recall_target=true 候选五日平均收益 | 命中收益观测数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 五路基线 | 414.45 | 17.07% | 11.25% | 12.16% | -3.253% | 9.754% | 85,435 |
| 五路基线 + R21-D | 494.75 | 16.93% | 13.10% | 13.17% | -2.999% | 9.538% | 101,100 |

R21-D 平均每天产生 86.64 个有效独有候选和约 13.85 个新增命中。相对等量随机扩容，命中优势为 +1.284 只/日，95% 区间 [+0.754, +1.922]；Recall 优势为 +0.244 pp，95% 区间 [+0.151, +0.353]；F1 额外贡献为 +0.145 pp，95% 区间 [+0.058, +0.249]。三项区间均为正。956 个 252 日滚动窗口的随机命中和 Recall 优势均为正。

自然扩容组合的 Recall 从 11.25% 升至 13.10%，F1 从 12.16% 升至 13.17%，Precision 下降约 0.14 pp。组合五日收益诊断从 -3.253% 改善至 -2.999%，仍低于评价池，不能视为账户收益。命中目标候选五日收益从 9.754% 变为 9.538%，对应有效观测数分别为 85,435 和 101,100。新增收益指标只描述 recall_target=true 股票的幅度，不替代召回命中和覆盖率。

五路基线仍未填满 500 只，B=500 固定预算替换不可判定。加入 R21-D 后有 7,507 个日级候选超出 500 上限并被截断。历史增量为正，但生产上线判断仍需基于数据来源契约和持续前瞻观察，不能把本次历史复验当作生产数据首次可用时间证明。

复验产物位于 output/recall_pipeline/r21_revalidation_2021_2025_v04/full_pipeline_replay_v3/：

- 统一 HTML 报告：multi_route.html
- 统一 JSON：multi_route.json
- 等量随机和固定预算报告：incremental_aligned/01b0937682a6a851/report.html
- 新规则候选 manifest：candidate_generation/recall/manifest.json
- 五路对齐 Stage 1 manifest：run/recall/manifest.json

### 早期三路基线实验归档

旧版按上一自然年同月的收盘封板次数排序。分钟审计脚本为 `archive/legacy_scripts/r21_minute_limit_up_audit.py`，事件 JSON 由 `python -m backtest.recall_pipeline.r21_same_month_limitup_research` 读取。已发布的 R21-D 排除同月，继续使用正式入口。

2021–2025 年的 1,207 个成熟日中，按当时三路基线和 B=500 评价，加入旧版后 Precision 从 16.620% 降至 16.405%，Recall 从 7.238% 升至 9.316%，F1 从 9.154% 升至 10.662%。此处仅记录历史实验，不能代表当前九路基线表现。
