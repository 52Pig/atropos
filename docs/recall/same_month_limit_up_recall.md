# R-21 去年同月涨停股票回捞详细设计 v0.2.0

**状态：** 分钟数据派生方案已确认，已完成五路基线 v2 复核。R21-D 进入独立区间验证，R21-C/D 不同时纳入，暂不正式上线。

**研究问题：** 股票在上一自然年同一月份出现封板涨停后，当前年份同月是否存在重复关注效应。该假设只研究月份重复性，不把历史涨停解释为当前月必然上涨，也不等同于新闻、题材或资金流信号。

## 1. 时间边界与事件定义

信号日为 T，当前年份为 Y、月份为 M。候选资格只读取 `(Y-1, M, 1)` 至 `(Y-1, M, 月末)` 的完整历史事件集合。当前年份同月 T 之前发生的涨停不进入本路由。信号在 T 收盘后形成，最早 T+1 执行。

主事件 `closed_limit_up` 由分钟行情合成。日线前收取上一交易日未复权有效收盘价，板块取项目证券基础资料中的静态板块分类，比例规则固定为主板 10%、科创板 20%、创业板 20%、北交所 30%。首个上市交易日排除，不作为历史涨停事件；复牌首日按所属板块的正常比例计算。ST 的 5% 涨停不作为 trigger，本设计不依赖逐日 ST 状态表，也不按 ST 比例计算。派生价格采用人民币分为最小单位、decimal half-up 舍入。

这里的 PIT 含义是：T 日收盘后生成信号，只使用截至 T 收盘已完成的 T 日分钟记录、上一交易日收盘、静态板块映射和上市日期。规则版本 `board_ratio_v1` 在运行前冻结，不从未来标签、当前涨停表或未来证券状态回填。分钟数据即使带有较晚的供应商修订时间，也不会因此变成未来信号字段；其研究数据集快照必须通过 manifest 指纹固定，以便审计和重放。板块映射是静态输入，记录来源快照指纹，不要求逐日 first-seen 链。板块或前收缺失时，该证券日为不可判定，不记作未涨停。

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

R-21 当前状态为 `five_route_review_complete_pending_independent_validation`。分钟派生输入已通过覆盖检查，候选已冻结，并在候选冻结后使用 v2 标签完成五路基线评估。R21-D 是当前首选独立验证版本。旧评价表只有在事件输入、规则和源快照可重放后才可作为可复现证据。

## 5. 解除阻塞条件

本次已完成 2021–2025 分钟派生日线、上一交易日收盘、板块映射、上市日期和分钟完整性检查。每个派生日保存了分钟转换 manifest、板块规则版本、比例和舍入方式。正式准入前需完成未参与策略筛选的独立区间验证，并复核生产数据契约。

## 6. 实现契约

本节冻结实现接口，不代表数据闸门已经通过。实现必须复用项目现有的 PIT 日线适配、证券身份、交易日历和候选输出 schema，不直接读取原始路径中的未来字段。

### 6.1 输入表

| 输入 | 必需字段 | 时间要求 |
|---|---|---|
| `daily_ohlcv` | `trade_date`, `security_id`, `code`, `pre_close`, `close`, `high`, `volume`, `amount`, `adjustment_weight` | 价格和成交字段在该交易日可用，代码保留六位前导零 |
| `minute_ohlcv` | `trade_date`, `security_id`, `code`, `minute_timestamp`, `open`, `high`, `low`, `close`, `volume`, `amount` | 只用当日已完成分钟；覆盖是否足以判断收盘封板须单独审计 |
| `security_reference` | `security_id`, `code`, `board`, `listed_at`, `delisted_at` | 静态板块映射和上市日期来自冻结的项目快照；上市/退市资格按日期判断 |
| `trading_calendar` | `trade_date`, `is_open` | 月份窗口按自然月边界，事件日只取开市日 |

每日 `pre_close` 从上一交易日有效未复权收盘派生。涨停规则常量由 `board_ratio_v1` 提供，不读取 `stk_limit`，也不需要 `limit_rule_daily` 或 `first_seen_at`。

### 6.2 事件判定

对证券 i 和交易日 d，先检查交易日、板块、上市状态、上一交易日收盘和分钟覆盖有效。设板块涨停比例为 `r(board)`，最小价格单位为 0.01 元：

```text
r(board) = 0.10 for main board
          = 0.20 for STAR or ChiNext
          = 0.30 for Beijing Stock Exchange
limit_up_price(i,d) = Decimal(pre_close(i,d) * (1 + r(board))).quantize(0.01, ROUND_HALF_UP)
closed_limit_up(i,d) = close(i,d) >= limit_up_price(i,d)
```

`close` 和 `high` 均由 T 日有效分钟记录重建，与 `pre_close` 使用同一未复权价格基准。若 `high >= limit_up_price` 且 `close < limit_up_price`，记录 `touched_limit_up=true`，但 `closed_limit_up=false`。ST 股票按普通所属板块比例计算，ST 的 5% 涨停价达不到派生的普通板块涨停价，因此不生成 trigger。首个上市交易日强制排除；复牌首日按普通板块比例。若上市日期、板块、前收或分钟日覆盖不足，事件状态为 `unknown`，不得当作未涨停。

事件表固定字段如下：

```text
trade_date,security_id,code,closed_limit_up,touched_limit_up,event_status,board,limit_up_ratio,limit_up_price,pre_close,close,high,source_type,rule_version,minute_source_fingerprint,board_source_fingerprint,reason_code
```

`source_type` 固定为 `minute_derived_board_rule`，`rule_version` 固定为 `board_ratio_v1`。所有价格为人民币元，前收及分钟 OHLC 均为未复权口径。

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

每次生成必须写入 `manifest.json`，至少包含：设计版本、route 版本、基线路线、K、B、交易日区间、交易日历指纹、分钟行情快照指纹、证券基础资料快照指纹、规则版本及板块比例映射、价格基准、tick 舍入方式、代码 commit、有效日数、空池日数和拒绝计数。规则版本是代码/配置版本，不是供应商逐日涨停数据的 first-seen 版本。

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

## 9. 2016–2020 独立区间验证

独立区间使用同一 PIT 分钟转换契约生成 2015–2020 日线输入，信号区间为 2016-01-04 至 2020-12-31，共 1,218 个信号日。五路基线为动量、R-18 OLS、R-10、R-22 F010 百分位版和 R-22 F008 反向版，新增通路为 R21-D。v2 标签在候选冻结后读取。

R21-D 日均新增 83.72 只，新增命中 13.06 只，独有候选精度 16.28%。相对等数量随机扩容，命中优势为 `+1.397` 只/日，95% 区间 `[+0.727, +2.091]`；随机 Recall 优势为 `+0.415 pp`，区间 `[+0.236, +0.606]`。命中优势为正的交易日比例为 54.7%，Recall 优势为正的交易日比例为 54.7%。候选五日平均收益为约 `-2.07%`，评价池约 `-1.70%`，超额收益约 `-0.36 pp`，仍不能把召回增量解释为盈利能力。

独立验证文件：

- `D:/tool/pycharm_workspace/atropos/output/recall_pipeline/r21_independent_validation_2016_2020/evaluations/978954e4b1d56387/report.html`
- `D:/tool/pycharm_workspace/atropos/output/recall_pipeline/r21_independent_validation_2016_2020/evaluations/978954e4b1d56387/summary.json`
- `D:/tool/pycharm_workspace/atropos/output/recall_pipeline/r21_independent_validation_2016_2020/runs/r21d_2016_2020/evaluations/c0e23394be3138a7/report.html`

运行限制：标准 Stage 1 收尾在 2019-11-28 至 2019-12-04 触发目标会话校验错误，因此候选文件完成后按输入指纹补写了冻结 manifest。该五路独立复核使用 1,218 个信号日，需在生产数据契约确认后再做一次完整流水线复验。这个限制不改变 R21-D 的独立区间结果，但当前不构成正式上线批准。
