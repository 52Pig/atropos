# R-04 历史盘口流动性真空详细设计 v0.1.0

## 评审状态

| 项目 | 当前状态 |
|---|---|
| 设计版本 | 0.1.0，已冻结为评审稿 |
| 研究阶段 | 仅允许无标签数据审计，未实现、未生成候选、未读取 v2 标签 |
| 研究阶段 | 仅允许无标签数据审计，未实现、未生成候选、未读取 v2 标签 |
| 主版本 | R04-A 历史卖方深度稀薄 |
| 对照版本 | R04-B 卖方深度耗损、R04-C 稳定稀薄 |
| 合并上限 | 按统一标准去重，最多 B=500 |
| 当前阻塞 | 本地未发现 2021–2025 历史盘口快照。MiniQMT 历史订单查询失败，缺少 first_seen 和修订链 |
| 当前阻塞 | 没有可证明覆盖 2021–2025 的历史盘口快照和供应商 first-seen/revision 链 |

## 1. 可证伪假设

信号日收盘前，卖方盘口的可见深度短暂低于该证券自身的历史常态，同时买卖价差仍处于可交易范围，说明小额买入对价格的冲击可能更大。该状态可能补充只使用已成交 OHLCV 的波动、成交活跃度和价格趋势因子。

“流动性真空”只描述可观察的盘口深度和价差，不解释为主力行为、真实供给意愿或必然上涨。成交量低、停牌、涨跌停封单和盘口缺失不能当作流动性真空。

## 2. 数据契约与 PIT 边界

### 2.1 必需输入

| 输入 | 必需字段 | PIT 要求 |
|---|---|---|
| orderbook_snapshot | trade_date, symbol, snapshot_at, received_at, bid_price_1..10, bid_qty_1..10, ask_price_1..10, ask_qty_1..10, last_price, volume, amount, status, source_id, revision_id | snapshot_at 不晚于信号截止时间，received_at 和 first_seen_at 必须可追溯 |
| trade_print | trade_date, symbol, event_at, price, qty, amount, side（若供应商提供） | 只用于已成交诊断，不把推断的主动买卖方向当作事实 |
| daily_ohlcv | open, high, low, close, volume, amount, adj_factor | 作为价格、成交和公司行动核对 |
| security_reference | symbol, listed_at, delisted_at, exchange, status | 以 T 日有效身份过滤证券 |
| trading_calendar | trade_date, is_open | 固定交易日窗口 |

盘口快照必须保留供应商原始字段、文件哈希、查询时间、数据版本和修订关系。不能把当前盘口重命名成历史盘口，也不能用日线或分钟 OHLCV 伪造未成交卖盘深度。

### 2.2 信号时间

信号日 T 的连续竞价输入截止 14:56:00。14:57 起的收盘集合竞价不进入主版本。最后 30 个连续竞价分钟槽定义为 14:27–14:56，每个槽最多使用一条按 snapshot_at 取最后有效快照。若供应商快照不是分钟频率，必须先登记固定重采样规则。

每只证券需要：

- T 日最后 30 个槽至少 27 个有效快照；
- 14:56 槽必须存在；
- 盘口价格满足 bid_1 <= ask_1，数量非负；
- 过去 T-20 至 T-1 至少 15 个交易日具备同槽历史深度。

不满足时记为 incomplete_orderbook_day 或 insufficient_history，不能当作深度为零。

## 3. 预登记计算

所有金额统一为人民币元。第 k 档名义深度为：

Dask(k,t) = sum(ask_price_j * ask_qty_j, j=1..k)

Dbid(k,t) = sum(bid_price_j * bid_qty_j, j=1..k)

主计算使用五档深度。对证券 i 的 T 日和每个槽 t，使用 T-20 至 T-1 同一槽的有效历史中位数：

Hask(i,t) = median(Dask(i,t-20:t-1))

为避免极小分母爆炸，要求 Hask(i,t) >= 10,000 CNY 且当前深度 Dask(i,t) > 0。深度稀薄度为：

thin(i,t) = log(Hask(i,t) / Dask(i,t))

买卖价差为：

spread(i,t) = 10,000 * (ask_1-bid_1) / ((ask_1+bid_1)/2)

盘口不平衡为：

imbalance(i,t) = (Dbid(5,t)-Dask(5,t)) / (Dbid(5,t)+Dask(5,t))

同一信号日内先按槽取中位数，再做当日横截面标准化。标准化使用有效股票的均值和样本标准差 ddof=1，有效股票少于 100 只时当天不输出主分数。

## 4. 候选版本

### R04-A 主版本：历史卖方深度稀薄

score_A = z(median(thin)) - z(median(spread)) + 0.5*z(median(imbalance))

要求平均价差不高于当日有效股票横截面 P90，且 T 日成交额不低于过去 20 日有效成交额中位数的 20%。按 score_A 降序取 Top100。

### R04-B 对照：卖方深度耗损

depletion(i,t) = log(Hask(i,t-1) / Dask(i,t))

使用最后 5 个槽的 depletion 中位数和同样的可交易性约束：

score_B = z(median(depletion)) + 0.5*z(median(imbalance)) - z(median(spread))

该版本只研究当日深度相对前一槽的耗损，不能与 R04-A 合并成一个未登记分数。

### R04-C 对照：稳定稀薄

要求最后 5 个槽中至少 4 个槽的 thin 高于该证券历史 thin 中位数，且价差没有超过横截面 P90。排序分数为最后 5 槽 thin 的中位数。该版本检验持续稀薄和单点异常的差异。

### 4.1 必须报告的消融

- 仅 thin；
- thin + spread；
- thin + spread + imbalance；
- 只使用全市场横截面阈值的活跃度对照；
- 使用成交量、波动率、流动性匹配的等数量随机对照。

不得在读取未来标签后决定使用盘口第 1、5 或 10 档，档位在无标签审计前冻结。

## 5. 股票池与缺失规则

只使用 T 日仍在交易股票池、上市满 20 个交易日、未退市且证券身份可映射的证券。ST、停牌、涨跌停封单和交易状态异常只按项目统一股票池规则处理，不从缺失盘口推断状态。

以下情况直接拒绝证券日：

- 任一主字段缺失或数量为负；
- 买一大于卖一；
- 有效槽少于 27 个；
- 历史同槽有效交易日少于 15 个；
- 历史深度分母低于 10,000 CNY；
- 快照时间晚于 14:56 或来源版本不一致。

每日输出拒绝计数和覆盖率。匹配覆盖率低于 90% 时，独立增量结论记为 not_determined_low_coverage。

## 6. 输出和 manifest

候选文件固定字段：

signal_date, symbol, route, score, rank, ask_depth_5, ask_depth_history_median, thinness, spread_bps, imbalance, valid_snapshot_count, history_day_count, rejection_reason, source_fingerprint

每次运行必须写入 manifest.json，包括设计版本、代码 commit、基线、K、B、时间区间、槽位定义、快照源指纹、供应商版本、有效/拒绝日数、覆盖率和规则哈希。候选冻结后才允许进入标签评估。

## 7. 无标签审计

在解封标签前完成：

1. 2021–2025 每年年初、年中、年末及连续 20 个交易日的盘口字段覆盖；
2. 快照 snapshot_at、received_at、first_seen_at 的时间顺序核验；
3. 第 1/5/10 档深度、数量单位和价格单位核验；
4. 同证券同槽历史窗口完整度和极小分母分布；
5. 供应商修订链和不可变快照重放；
6. 与现有分钟 OHLCV 的证券、交易日、价格和成交额映射；
7. R04-A/B/C 的候选重合、覆盖、异常值和缺失原因。

当前 MiniQMT 历史订单查询无法返回可审计的历史订单簿结果，因此本审计尚未通过，不进入候选开发或标签回测。

### 2026-12-23 公开接口核验与 Hold 决定

已核对迅投 XtQuant 官方 Level-2 文档。官方将 `l2quote` 定义为 Level-2 实时行情快照，并明确 Level-2 的 `get_l2_*` 接口没有历史数据存储，跨交易日后数据会清理。官方 `download_history_data` 只覆盖普通历史行情下载，不能补回历史十档盘口。文档入口：[XtQuant Level-2 行情说明](https://dict.thinktrader.net/nativeApi/xtdata.html)。

本机对 `605090.SH` 调用 `get_l2_quote` 仍在 QMT 原生返回值转换阶段失败，QMT 数据管理下载也未在项目数据目录生成可读取的十档文件。现有 `tdx/extended_quotes` 为空，`quotes` 和 `transactions` 仅有 2026 年近期分区。

已做的外部来源核验：Tushare 公开接口目录有历史日线、分钟和 Tick，未发现历史 Level-2 十档接口；当前环境未安装 `easy_tdx` 或 `tdxquant`，仓库中可见的 `tdxquant_canonical_export.py` 是项目导出工具，不提供历史盘口数据；GitHub 公开仓库检索 `xtquant l2quote historical`、`tdx level2 history`、`easy_tdx level2` 和 `tushare level2`，未找到可直接回放 2021–2025 A 股十档快照的公开数据集或接口。

因此 R-04 记录为 **hold / data_blocked**。解除条件是取得独立的历史 Level-2 供应商归档，且每条记录含十档价格与数量、盘口时间、接收时间、证券身份和版本指纹，并通过 2021–2025 覆盖审计。没有满足条件前，不用分钟成交或普通行情模拟盘口深度，不生成候选，不读取标签。

## 8. 评价计划与准入门槛

审计通过后，候选冻结并使用当前正式召回基线，按项目统一 v2 评价：

- 单路 Precision、Recall、F1、Lift、空池日、有效分母；
- 基线合并池与 R04-A/B/C 的自然扩容，去重后最多 B=500；
- 独有候选 Precision、独有 Lift、日均新增候选和新增命中；
- 等数量随机命中、Recall、F1 优势及 20 日区块 bootstrap 95% 区间；
- 年度、252 日滚动窗口、事件日/非事件日和匹配覆盖；
- 仅在双方共同填满预算时报告固定 B=500 替换；
- recall_target=true 候选五日收益和有效观测数作为诊断，不替代召回准入。

预登记建议门槛为日均新增有效命中至少 1 只、合并 Precision 下降不超过 0.2 pp、随机命中/Recall/F1 优势区间下限均大于零，并且相对成交活跃度、波动率、流动性匹配对照具有独立增益。任一主版本失败即停止该版本，不用其他版本的标签结果补救。

## 9. 研究边界

R-04 只研究召回层候选。它不构造交易账户，不报告年化收益、Sharpe 或账户回撤作为召回准入证据。没有历史盘口数据时，不能以分钟成交数据替代卖方未成交深度，R-04 保持 data_blocked。

## 10. 本地可开发性审计结论

在本地行情、TDX、Tushare 依赖和 MiniQMT 可读接口中，没有发现覆盖 2021–2025 的历史买卖十档盘口快照。MiniQMT 的历史 get_l2_order 查询在 CFQuant 响应转换阶段失败。现有 minute OHLCV、quotes、auction 和 transactions 文件不含未成交卖方深度，不能替代本设计的 orderbook_snapshot。

R-04 详细设计已经达到评审和无标签审计要求，但数据契约未满足。当前不进入候选实现、候选冻结或标签回测。

