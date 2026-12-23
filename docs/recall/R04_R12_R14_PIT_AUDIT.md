# R-04 / R-12 / R-14 PIT 可开发性审计记录

**审计日期：** 2026-12-22  
**分支：** \`research/cfquant-pit-data-audit\`  
**边界：** 只读本地数据目录和 MiniQMT 查询结果。未生成候选、未读取 \`recall_target/v2\`、未运行任何策略回测。

**2026-12-23 复核：** 用户反馈近期数据已下载。本次重新核对了 TDX 盘口目录、QMT/TDX 财务 PIT 视图、新闻归档和估值源。新增财务数值记录不等于历史首次可用与修订链已补齐，故按字段实际证据更新下述结论。

## 结论总表

| 策略 | 当前状态 | 审计结论 |
|---|---|---|
| R-04 | \`data_blocked\` | 本地没有 2021–2025 历史盘口快照。分钟成交数据不能替代未成交卖方深度。MiniQMT 的历史订单查询也没有返回可审计结果。 |
| R-12 | \`implementation_ready_audit_pending\` | 2021–2025 新闻文件存在，`published_at` 可用于判断事件是否早于信号日，因此不阻塞代码适配和特征开发。样例的 `first_seen_at` 集中在 2026 年、`related_symbols` 为空，仍阻塞严格生产可得性证明和正式候选冻结。 |
| R-14-A/B | \`audit_ready_blocked\` | Eastmoney 历史估值有 2020–2025 的 1,455 个日分区，包含 PB、PE 和市值，字段覆盖适合继续做无标签审计。分区的 \`observed_at\` 发生在数据生成期，供应商修订链未验证，因此不能进入正式候选开发。 |
| R-14-C | \`data_blocked\` | 财务版本链、first_seen、累计值拆分和修订关系尚未闭合，继续等待财务 PIT 审计。 |

## R-04 历史盘口

在 \`D:\\tool\\dataset\\source_data\\tdx\`、\`source_data\\quant_data\`、Tushare minute dependencies 和其他本地数据目录中，没有发现覆盖 2021–2025 的历史买一至卖十盘口快照文件。TDX 目录中的 \`quotes\`、\`auction\`、\`transactions\`、\`board_members\` 等目录属于行情、竞价或成员数据，不包含可重放的逐时盘口深度。

本机 MiniQMT 只读核验结果：

- \`get_l2_order\` 的单证券历史查询在 CFQuant 响应转换阶段失败。
- 单证券 2021-01-04 分钟行情下载后读取为空，不能用它证明盘口覆盖。
- 当前结果没有 \`snapshot_at\`、\`received_at\`、\`first_seen_at\` 和供应商修订链。

R04-A/B/C 设计公式已经冻结，但数据契约没有满足。不能用成交量、成交额或分钟价格推导卖方未成交数量。

## R-12 历史新闻

\`D:\\tool\\dataset\\source_data\\news_data\` 具有 2021–2025 的逐日 JSONL 文件。审计样例保留了 \`published_at\`、\`first_seen_at\`、\`event_id\`、\`related_symbols\` 等字段，但存在关键时点问题：

- 2021、2022、2024、2025 文件样例的 \`first_seen_at\` 均在 2026 年 11 月之后。
- 样例 \`related_symbols\` 为空，不能据此建立证券候选映射。
- 新闻归档覆盖表能够说明抓取记录数量，但不提供历史首次可见证明和完整证券映射版本。
- 当前 MiniQMT 没有补出历史新闻原文、first_seen 和证券映射链。

因此 2021–2025 的归档可用于历史适配、证券映射及特征开发。候选器开发阶段以 `published_at <= signal_cutoff` 作为事件时间边界，不能使用晚于信号日公开的新闻。`first_seen_at` 用于上线前验证供应商是否在当时已提供该事件，缺失时标记为生产契约未确认，不阻塞代码开发。正式候选冻结与标签评价仍需完成证券映射、版本和生产时点审计。

## R-14 估值字段

### 已发现的历史估值源

\`D:\\tool\\dataset\\source_data\\eastmoney\\historical_reference\` 覆盖：

- 2020-01-02 至 2025-12-31
- 1,455 个交易日分区
- 6,909,292 条证券日记录
- 记录字段包含 \`non_limited_a_market_cap_cny\`、\`total_market_cap_cny\`、\`pe_ttm\`、\`pb_mrq\`、证券身份和风险警示名称
- 正 PB 记录 6,874,904 条
- 正 PE 记录 5,515,457 条
- 流通市值字段记录 6,909,292 条

这证明 R14-A/B 具备进一步做字段覆盖、单位、证券映射和有效分母审计的输入基础。它没有证明生产时点合规。

### PIT 限制

Eastmoney 分区记录的 \`observed_at\` 是 2026 年 11–12 月的生成时间，而不是 2020–2025 的供应商首次可用时间。现有估值 manifest 也明确记录 \`provider_revision_history_verified=false\`。因此：

- 不能把 \`trade_date\` 当作字段首次可用时间。
- 不能把当前历史快照当作未修订原始版本。
- 不能在修订链未验证时冻结 R14-A/B 的生产候选输入。
- 当前项目 PIT valuation 快照只输出 market cap 和 PE，没有 PB。

R14-A/B 当前可以继续无标签审计，重点是字段来源、effective_date、PB 映射和修订链。R14-C 还需要财报 \`first_seen_at\`、公告版本、累计值拆分和修订关系。

财务补数以巨潮资讯及交易所公告原件为时间和修订证据，以通达信及 Tushare 核对结构化数值。首次公开、历史接收和回抓时间分别记录。参见[财务 PIT 数据源核验](FINANCIAL_PIT_SOURCE_AUDIT.md)。

## 开发准入条件

### R-04

必须获得覆盖 2021–2025 的历史盘口快照，字段至少包括买卖十档、盘口时间、接收时间、证券身份和版本指纹，并通过 first-seen、修订链、槽位完整度和单位审计。

### R-12

必须获得逐事件的首次可见时间、发布时间、证券映射版本、原文或正文哈希、修订关系和来源指纹。正式 PIT 模式要求验证版本和时间证据。归档开发按 R-12 设计使用 published_at 时间代理。

### R-14-A/B

必须完成 PB 历史源、effective_date、证券映射、单位和供应商修订链审计。审计通过后才能冻结 manifest、实现候选并读取标签。

### R-14-C

必须在 R14-A/B 之外完成财务 first_seen、公告版本链、累计值拆分和修订链审计。财务数据不通过时，不得用 R14-A/B 结果替代 R14-C。

## 最终状态

三份详细设计均已达到评审和无标签审计要求。各路当前状态如下。

- R-04：数据不可用，停止开发。
- R-12：可进入候选器实现和无标签适配，按 `published_at` 做未来函数边界；正式生产接入和标签评价待完成 `first_seen_at`、证券映射与版本审计。
- R-14-A/B：进入无标签 PIT 审计，不生成候选。
- R-14-C：继续数据阻塞，不开发。

### 2026-12-23 数据下载后复核

- R-04：`tdx/extended_quotes` 递归文件数为 0；`tdx/quotes` 只有 15 个 2026 年 11–12 月近期分区，`tdx/transactions` 也只有 2026 年近期分区。没有 2021–2025 买卖十档价量快照，不能用成交数据替代盘口深度。
- R-12：2021 年逐日 JSONL 抽查仍见 `first_seen_at` 为 2026-11-27，`related_symbols` 为空。`published_at` 可作为代码开发和未来函数检查的事件时间边界，但不是历史接收证据。近期 QMT 财务下载不改变新闻时间或证券映射证据。该路可开发，生产 PIT 契约仍待审计。
- R-14-A/B：项目估值快照 manifest 记录 5,404,120 行、2020–2025 输入，并明确 `provider_revision_history_verified=false`。Eastmoney 2021-01-04 分区字段包含 PB/PE/市值，但 `observed_at` 为 2026-11-23。当前数据可支持字段和覆盖审计，不能证明历史供应商修订链已闭合。
- R-14-C：`tdx/financial_facts_pit/manifest.json` 含 2017Q1–2026Q3 共 39 个报告期、184,691 条记录；BaoStock 补充公告日期 1 条，仍有 72 条缺失。记录的 `observed_at` 是本地归档时间，`announce_date` 不等于历史接收时间。QMT 下载补齐了部分结构化财务数值，尚未补齐逐版本历史可用时间和修订关系。

本轮未生成候选、未读取标签、未运行回测。R-04 仍数据阻塞；R-12 仅限归档适配；R-14-A/B 仅限无标签字段审计；R-14-C 仍数据阻塞。

### Hold 状态

| 策略 | Hold 原因 | 可恢复条件 |
|---|---|---|
| R-04 | 官方 Level-2 接口不提供跨交易日历史存储，本地也没有历史十档归档 | 获得可重放的历史 Level-2 供应商数据并完成字段、覆盖和 PIT 审计 |
| R-12 | `published_at` 足以开发，但 52,518 条新闻均无稳定证券映射 | 补充可追溯证券映射或完成带版本和歧义拒绝的名称映射表 |
| R-14 | 估值交易日快照存在，但供应商修订链和历史有效时点无法确认，财务版本链也未闭合 | 结题归档。只有取得带生效时间和版本链的估值/财务源才重新立项 |

### 2026-12-23 可继续工作的产物

- R-12 归档适配和无标签审计已完成，真实映射覆盖率为 0%，因此保持 `hold / mapping_blocked`，不生成候选或读取标签。报告：`output/recall_pipeline/r12_news_archive_audit/summary.json`。
- R-14-A/B 字段覆盖审计已完成，1,212 个分区、6,002,175 条记录，但交易日快照不能证明历史生效时间，R-14 结题归档。报告：`output/recall_pipeline/r14_valuation/label_free_audit_2021_2025/manifest.json`。

### R-04 外部来源排查

已核对 Tushare 的公开接口目录、XtQuant 官方 Level-2 文档、当前环境的 `easy_tdx`/`tdxquant` 可用性以及 GitHub 公开仓库检索。Tushare 只列出历史日线、分钟和 Tick 数据；XtQuant 文档明确 Level-2 `get_l2_*` 没有跨交易日历史存储；当前环境没有可导入的 `easy_tdx` 或 `tdxquant` 包，仓库中的 tdxquant 文件是导出脚本；GitHub 未找到可直接回放 2021–2025 A 股十档快照的公开数据集。R-04 维持 hold，等待商业历史 Level-2 数据或用户提供可解析原始归档。

用户在 QMT 数据管理中补充下载 `605090.SH` 高级数据后，直接调用 `get_l2_quote([], "605090.SH", "20261223", "20261223", 3)` 复核，MiniQMT/CFQuant 返回 `Unable to convert function return value to a Python type`。在 `D:\tool\dataset` 及项目现有专用数据目录中也未发现该下载生成的可读盘口文件，因此尚不能确认高级数据是否包含 R-04 所需的买卖十档字段。

