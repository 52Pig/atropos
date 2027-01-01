# Hermes 每日股票池来源与独立召回通路对照

**研究单位是每日入池规则。** 12 个策略入口对应 6 份夜间规则池、1 份盘前多因子评分、1 份外部题材评分和 1 套盘中自算逻辑。三个双池入口共用前两份规则池。第 1–4 节仅解释历史来源。第 5 节起定义 Atropos 独立通路，不接入盘中交易。N-15 至 N-22 均已实现并分别完成 v2 回测，仅 N-18 已发布。

## 1. 先从产物反查生产者

2026-12-30 只读核对 Hermes 本地源码（HEAD `c8bc2c3`）、`conf/config.ini`、`conf/config.local.ini`、Windows 任务与存档。Hermes 根为 `D:/tool/pycharm_workspace/Hermes/`，下表脚本相对该根。D 代表文件名中的 YYYYMMDD。前七行文件在 `D:/tool/dataset/strategy_data/`，另两行见表。编号供需求清单、版本和报告引用。

| 池 | 生产脚本或方法 | 日产物 | 消费策略和入口文件（strategy/ 下） | 本机存档数量及首末文件日期 |
|---|---|---|---|---|
| P1 | `etl/3_inv_ma_bt_data_52.py` | `inv_ma_bt_52_D.json` | 01 InvMABT52（inv_ma_bt_52.py）及 03–05 | 305，20250825–20261116 |
| P2 | `etl/3_rt_reverse_moving_average_bull_track_data_v5.py` | `opt_rtrma_D.json` | 02 ReverseMABULLV5（reverse_moving_average_bull_track_v5.py）及 03–05 | 293，20250905–20261117 |
| P3 | `etl/3_mh_zt_data_1.py` | `mh_zt_1_D.json` | 06 MHZTV1（mh_zt_1.py） | 254，20251009–20261116 |
| P4 | `etl/3_zt_data_1to2_over.py` | `zt_1to2_over_D.json` | 07 Zt1To2Over（zt_1to2_over.py） | 253，20251009–20261116 |
| P5 | `etl/3_zt_data_2to3_over.py` | `zt_2to3_over_D.json` | 08 Zt2To3Over（zt_2to3_over.py） | 281，20250910–20261116 |
| P6 | `etl/3_zt_data_3to4_over.py` | `zt_3to4_over_D.json` | 09 Zt3To4Over（zt_3to4_over.py） | 265，20250908–20261116 |
| P7 | `etl/prepare_multi_factor_data.py` | `multi_factor_scores_D.json` | 10 MultiFactorV1（multi_factor_v1.py） | 107，20260524–20260921 |
| P8 | `strategy/daily_rotation_v1.py` 内的 `_load_data → _mkt → _signal` | 内存字典，无独立日池文件 | 11 DailyRotationV1 | 盘中现场计算 |
| P9 | `run.py:477–495` 指向 `D:/software/atropos/export_theme_momentum_scores.py` | Hermes 的 `logs/theme_momentum_scores_D.json` | 12 ThemeMomentumV1（theme_momentum_v1.py） | 3，20260518–20260731，指定导出脚本缺失 |

### 双池复用和交易边界

| 编号与入口 | 读取方式 | 盘中再处理 |
|---|---|---|
| 03 DxMhV1V2Merge，`strategy/dx_mh_v1_v2_merge.py` | P1、P2 各取最新文件，先后追加入选代码 | MA5 变化率 |
| 04 DxZtV1V2Merge，`strategy/dx_zt_v1_v2_merge.py` | 同上，未发现单独的涨停池输入 | 同样按 MA5 变化率，不能因名称有 Zt 就归入断板池 |
| 05 DxMhV3，`strategy/dx_mh_v3.py` | P1 后追加 P2，显式去重 | `_compute_score` 使用 MA5/10 变化、RSI、量能、低点距离、连跌，权重 25/15/20/15/15/10% |

只评选池时 03–05 共用一次同日集合并集。20261116 的 P1、P2 分别 139 和 13 只，交集 0，并集 152。不得先各取 Top100 再合。01、02 也使用盘中 MA5 变化率，该分数不在夜间筛选式里。买卖、持仓、委托和账户过滤不进入入池规则。若要研究盘中二次选股，独立登记信号时点和版本，禁止将次日价格写回前一晚。

`run.py:346–356,504` 默认从 `[strategy] name` 加载，可由 HERMES_CONFIG_FILE 指定文件。本轮 10–12 在默认启用列表，01–09 来自历史配置。Top10V8V1、AIRiskDragonV1、DragonV6 按要求排除。启用配置不证明任务仍在产出。

## 2. 每日调度和原始数据

Windows 任务文件夹 `\quant_online\` 下登记的动作均指向上述 Hermes 的 etl 目录。表中时间为日触发器配置的本地时间，**本次核查这些任务全部 Disabled**。只读取任务定义和最后运行记录，未触发任务。最近返回码 0 仅表示进程正常退出。

| 时间 | 任务名（省略 .py） | 最后运行日 / 返回码 |
|---|---|---|
| 08:30:00 | prepare_multi_factor_data | 20261117 / 0 |
| 09:35:45 | 1_run_stock_pools | 20261117 / 1 |
| 19:11:20 | 2_rt_download_hs_quant_base_from_qmt | 20261116 / 1 |
| 20:09:08 | 3_zt_data_3to4_over | 20261116 / 0 |
| 20:14:36 | 3_inv_ma_bt_data_52 | 20261116 / 0 |
| 20:15:59 | 3_mh_zt_data_1 | 20261116 / 0 |
| 20:16:40 | 3_zt_data_1to2_over | 20261116 / 0 |
| 20:25:20 | 3_zt_data_2to3_over | 20261116 / 0 |
| 20:43:00 | 3_rt_reverse_moving_average_bull_track_data_v5 | 20261117 / 0 |

1. **准入池。** `etl/1_run_stock_pools.py:28–82` 从 QMT 沪深 A 股取 SH/SZ，排除无详情、名称含 ST、代码以 3 开头和 InstrumentStatus≥1 的股票。超过 10 只时覆盖 `D:/tool/dataset/stock_pools.json`，六位代码为键，含完整代码、名称、流通股本、总股本和板块。没有逐日版本保证。P7 运行早于当天更新，不能假设读到了当日新池。
2. **分钟行情。** `etl/2_rt_download_hs_quant_base_from_qmt.py` 读取准入池，写 `D:/tool/dataset/quant_data/hs_quant_base_D.json`，按行 JSON。旧版 `i[1]` 是流通市值，来源 `utils/utils.py:get_stock_info` 将东方财富 f117 除以 1e8，单位亿元。新字典结构不得按数组下标读取。另有 19:30 的 easy_tdx_quant_data_daily，不能据名认定与旧 QMT 同口径。
3. **夜间选池。** P1–P6 用 XSHG 当日交易日检查，按文件日期不晚于 D 的记录升序加载，未必有 D 当日完整数据。以准入池代码为键，逐股算 `is_target` 字符串。历史样本按 GB18030 解码，Hermes 按 GBK 读取。文件含未入选股票，只有 `"1"` 入池。附带 `last_close/last_open/last_volume` 等序列和 `.json.meta` 统计（processed_date、history_days_used、pools_size、target_num）。这是策略入池标志，与标准数据集的 `recall_target` 无关。
4. **使用时点。** D 晚生成的池最多作为 D 收盘后信号，在产出完成后供下一交易日使用。历史入口按前缀取最新文件，双池日期可能不一致。回放只取指定日和指定版本，要求实际行情末日、生成时间、最早可用时间均通过校验。缺数不能沿用旧文件。P2 的 V4 也写同名前缀，源码日期固定为 20250908，已注册日任务指向 V5，不能把整个目录都归为 V5。
5. **Forge 关系。** Hephaestus-Forge 历史提交 `88cee2f` 的 `src/experiments/incubate/check_mh_zt_data_1.py` 和 `check_zt_data_{1to2,2to3,3to4}_over_1.py` 第 139 行读取 P3–P6 做检查。以上是消费证据。未找到这些脚本负责上述日池生产的证据。旧实验在 `4e5c99f` 清理。

## 3. 从生产代码还原筛选公式

### P1–P6 共用字段与窗口

以下下标 0 表示最新有效记录，1 表示上一条，依此类推。旧版按可得记录滚动，缺失可能压缩交易日。C、O、V 表示历史程序实际代入的价格、开盘代理和成交量。rᵢ=(Cᵢ−Cᵢ₊₁)/Cᵢ₊₁。MA(n,i) 取从 i 往前 n 条的算术均值。Uᵢ 表示旧程序的 `abs(C[i] - round(C[i+1]*1.1, 2)) < 1e-6`。复算须保留 Pandas 滚动均值和 NumPy 浮点舍入。U 只描述原版 10% 近似规则。

- 旧选池器使用 `d[-1][4]`、`d[1][1]`、`sum(row[5] for row in d[:-10])`。按旧 QMT 写入器数组顺序 [时间、开、收、高、低、量、额、…]，第 5 列是末条最低价，第 3 列才是收盘价。O 为第二条开盘，V 排除最后十条，不能直接改写成日开盘和全天成交量。样本中末条低收常相等，不能据此断定原运行实际使用的字段版本。
- P1 最多读 100 日，P2 最多 254 日，各至少 40 条。P3–P6 最多读 100 日，至少 70 条。旧历史不足时不能入池。P1、P2 对市值缺失存在默认负数或零误入风险，新版须拒绝未知值。

### P1 回撤后放量收阳

`3_inv_ma_bt_data_52.py:270–284` 同时要求：

- 流通市值 <500 亿元，r₁ 非零且 C₁<O₁。源码把收益直接当布尔值，允许高开收阴但仍较前日上涨。
- X=max(C₆,C₇)，(C₁−X)/X <−5%。只比较这两个锚点。
- C₀≥O₀，−0.56%≤r₀<6%，V₀>V₁。

### P2 连续缩量且 MA5 走弱

`3_rt_reverse_moving_average_bull_track_data_v5.py:236–294` 最终选择 is_t3。流通市值 <490 亿元，r₀、r₁ 均 <6%，V₀<V₁<V₂，最近五条均不满足 U。令 kᵢ=MA(5,i)/MA(5,i+1)−1，要求 k₀<−1.5%、k₁<0、k₂<0。后续 OR 已由 k₀ 条件满足。**连续下降的是 MA5 和量，日 K 线无需连续收阴。**

### P3 七日内首次形成均线多头

`3_mh_zt_data_1.py:318–436` 排除 688 开头且要求 C₀<40。令 Mᵢ 为 MA5>MA10>MA20>MA30。存在 i∈[0,6]，满足 Mᵢ 且 Mᵢ₊₁ 不成立，并且最近 max(3,i+2) 条的各日 r 均 <6%。七种情况取并集。今天不一定仍为多头，四线同步上升不属于此日池条件。

### P4–P6 断板观察池

分别查 `check_1to2_failure_pattern`、`check_2to3_failure_pattern`、`check_3to4_failure_pattern` 和调用方最终 OR。n 为连板数，j 为连板后实际观察条数。存在允许的 j，使以下三项同时成立：

1. 最近 j 条 r₀ 至 rⱼ₋₁ 各自小于 6%，仅未涨停仍可能被排除。
2. 从 j 到 j+n−1 共 n 条全部满足 U。
3. r[j+n+1]<6%。三份脚本都跳过了紧邻连板的 j+n，原样复算保留该偏移，纠偏版必须另立版本。

| 池 | n | 实际 j | 价格条件与易错点 |
|---|---:|---|---|
| P4 | 1 | 1–20 | 无 40 元上限 |
| P5 | 2 | 2–20 | C₀<40。算了 j=1 但最后 OR 未包含，纳入会改变名单 |
| P6 | 3 | 1–7 | C₀<40。第 8–20 项重复调用 6 或 7，未扩展至 20 天 |

### P7 多因子盘前评分

`prepare_multi_factor_data.py:36–249` 从准入池取带交易所后缀的 code，QMT 日线请求 [D−180 自然日,D−1 自然日]，至少 30 行。随后对价格、量再做 `[:-1]`，截后至少 25 条。若返回截至前一交易日，实际末条为前二交易日。必须记录真实末日，不可直接写成昨日收盘。用截后序列，均量 V5 为最近五条均值，V5×最新价格 ≥1000 万才纳入。历史量单位须核验。

截面 Z 为减均值后除总体标准差（小于 1e−10 改用 1），截在 [−3,3]。得分为：

`0.35 Z(C₀/C₂₀−1) + 0.20 Z(1−C₀/C₅) + 0.30 Z(−std(最近20个日收益)) + 0.15 Z(−V5)`。

末项为负均量。评分降序最多 600 个写入 UTF-8 JSON 的 scores，并存 date、generated_at、stock_count、factor_weights。Hermes 后续选前 20 属交易层。任务最后运行晚于最新文件日期，返回码不能替代产物验证。

### P8 盘中自选

`daily_rotation_v1.py:70–138,172–298` 在正常交易模式 14:50 起从 QMT 沪深 A 股取全推快照和历史日线。行情至少 100 只，技术样本中收于 MA20 上方比例 ≥40%。按旧实现 ATR 比例 0.5%–5%、振幅/开盘≤10%、量比≥0.3、缺口≥−5%、开盘至当前收益≥−9%。行业题材输入为 `D:/tool/dataset/kpl_all_sector_stocks_details.csv`。每题材至少三只有效股，强度为当日开盘至当前收益均值。

- tv 为个股所属题材强度平均，ma 为最近日线收盘高于 MA5/10/20 的个数减 1.5，vr 为最近日量除前五日均量。
- 令 p 为当前价，o/h/l 为截至快照的开高低。rec 仅在缺口位于 (−5%,−0.5%) 时取 p/o−1，否则为零。ps=1−2×|(p−l)/(h−l+1e−8)−0.65|，vp=p/((h+l)/2)−1，ld=min(p/l−1,0.05)。
- 得分 `25 tv + 0.20 ma + 15 rec + 0.15 ps + 0.10 clip(100 vp,−2,2) + 10 ld + 0.05 vr`，大于 −10 才入选，不足 15 只退出，否则取前 15。历史代码缺口基准取日线倒数第二行，须同时核对请求截止日。无法用 D 收盘价代替盘中快照。没有历史题材成员证据时不评原版。

### P9 外部题材评分

`theme_momentum_v1.py:43–118` 取文件名最新的一份，再取 theme_scores 中最新日期。取主题分前三，按同日 stock_scores 降序，从 theme_map 匹配第一个尚有名额的热门主题，每主题最多三只、总数最多九只。文件来自外部导出，run.py 在启动时检查并尝试更新。未确认独立的定时导出任务、上游两种分数公式和历史成员版本。禁止用消费端 Top3 规则冒充完整生产公式。保留数据阻塞状态。

## 4. 无标签存档交叉验证

直接使用六种文件各自保存的 last_close、last_open、last_volume、circ_mv 和代码，按第 3 节重新构造名单，最后才比对原文件 is_target。三天共 18 组，新增和漏掉的代码均为零。下表为实际入池数，括号为源 JSON 的 SHA-256 前 12 位，供定位样本。2026 样本仅用于验证旧程序行为，未进入效果评价。

| 池 | 20251231 | 20260630 | 20261116 |
|---|---:|---:|---:|
| P1 | 9 (e71b44d253b3) | 179 (596b7eb735e9) | 139 (ca61323b4265) |
| P2 | 16 (083619d6b43b) | 433 (a22f0962709a) | 13 (232f5613ffd3) |
| P3 | 490 (3790bba69be4) | 81 (fbb717da9591) | 227 (1accac66fcc8) |
| P4 | 391 (53c07b21cdd2) | 481 (31b0081c89fc) | 385 (9ae562caf226) |
| P5 | 42 (ccd3abdfa795) | 34 (b794e3526e59) | 37 (ebaaaa81566b) |
| P6 | 11 (1c2bdde48096) | 4 (e9f527ec4f80) | 6 (291d4e80136c) |

**尚未通过从原始行情到日池的复现。** 20261116 的 P1 含 3,652 行，与现存同名日行情有 3,648 只代码相交，其中 3,628 只可核对末价和量。末价按绝对误差小于 1e−6 仅 14 只一致，排除末十条的量精确一致 0 只。相交样本末分钟收盘与最低价全部相同，不能把差异简单归因于列号。现存行情的 i 全为字典，旧代码按数组读取。行情文件修改于 11 月 26 日，池文件修改于 11 月 16 日。旧行情任务当日返回 1，P2 的 11 月 16 和 17 日文件逐字节相同。可能涉及行情版本变化或交易日滞后，证据不足以锁定具体原因。不得将同名文件直接视为原输入。

## 5. Atropos 原生召回设计 v0.1.0（已回测）

目标是检验回撤修复、缩量走弱、均线转多、断板观察及横截面打分能否补充九路遗漏。初次对照时仅在 Stage 1 增加八个 exploratory 因子。禁止调用 QMT、xtquant、Hermes、旧日池、旧行情导出、Forge 实验排名或其他路输出选股。第 4 节中的旧快照差异不阻塞本版。历史复验冻结原九路配置和 F51。

<a id="inputs"></a>

### 5.1 输入、单位与时点

**直接读取已发布动量基线使用的本地 PIT 日线。** 参照 [recall_locked_momentum.json](../../config/recall_locked_momentum.json)，使用 [CsvDataSource](../../src/market_data/csv_source.py) 与流水线按日限制的 data_source，配置路径相对 config 目录解析。八路共享只读输入，不依赖动量候选、Hermes 日池、QMT、Tushare 请求缓存或外部下载。下表路径相对项目的 `output/recall_pipeline/`。

| 配置 | 本地文件与使用规则 |
|---|---|
| data_root | `pit_momentum_2021_2025/daily_market/<六位代码>.csv`。price_adjustment=raw，volume_unit=shares。get_bars 只取截至 T 的交易日，date、open、high、low、close、volume（股）、amount（元）、adj_factor、prev_close。禁止重复乘 100 或重复还原原价 |
| sector_data_path、corporate_actions_path | `pit_momentum_2021_2025/point_in_time_status.csv`、同级 corporate_actions.csv。get_universe、get_is_st、get_is_suspended 结合当日有效状态和行情校验，禁止把未知状态默认当正常。状态文件仅列 symbol、date、is_st，未证明的特殊状态需另核，不能声称已经覆盖 |
| point_in_time_fundamentals_path | `pit_valuation_2021_2025/fundamentals/YYYYMMDD.csv`。通过 get_fundamentals 取 T 日生效的 market_cap，核对来源无同名字段覆盖。该字段为流通市值（元），已按下一交易日可用落盘，不再滞后一天。除以 1e8 后比较 500、490 亿元。缺失仅拒绝 P1、P2 及并集 |
| recall_pipeline.external_inputs | 绑定 pit_momentum_2021_2025/pit_conversion_manifest.json 和 pit_valuation_2021_2025/fundamentals/manifest.json，记录输入和配置指纹 |

跨日 MA、回撤及收益用原价乘各日 adj_factor，rᵢ=Cᵢ/Cᵢ₊₁−1。40 元限制、成交估算及限价用原价。原收盘与 prev_close 先按分取整，普通主板以当日 prev_close × 1.10 按 Decimal ROUND_HALF_UP 取至 0.01 元，涨幅不足一档按一档。参考价缺失、特殊限价、无价格限制或公司行动基准存疑时拒绝相关判定。不得用当日收盘倒推限价。

T 收盘后形成信号，最早 T+1 开盘前使用。按 get_trading_days 核对连续交易日，不压缩缺日。日线来自 quant_etl 的 point-in-time 分区，常规运行不重复扫描分钟文件。原始分区仅用于排查差异，禁止静默切换数据源。市值清单的 provider_revision_history_verified=false，历史回放不能证明供应商首次发布时间和修订链。

**本地核查。** 日线目录有 5,925 份 CSV，转换清单覆盖 2020–2025。对照已发布 R-10 的 1,212 个信号日和此前 70 日，000001 日线和市值分区均覆盖 1,282 日。20210104 的 000001 原收盘 18.60 元、前收约 19.34 元、成交量 155,421,900 股，与分钟复算一致。该日生效流通市值为 3,753.0726 亿元，当日收盘后产生的 3,609.47 亿元不可提前使用。仍需逐股审计。

### 5.2 八条独立通路

首版共同限定沪深主板 A 股（600/601/603/605.SH、000/001/002/003.SZ 前缀），连续 70 个交易日有效。窗口内缺行、停牌、ST、退市整理、状态未知、异常 OHLC、非正价格/量额均拒绝。连续要求同时避开上市初期和复牌首日。以当日历史证券身份核验 A 股，不使用当前上市名单。证券日主键重复或源文件损坏停止。以下沿用第 3 节的倒序下标和条件，改用上表字段。U 取原收盘严格等于涨停价。每路每日分数降序、同分规范证券代码升序，前 100 只，不补足。分数须有限。所有阈值为预登记提案，不按标签调整。

| 编号 | 独立设计 | 路由及运行目录名 | 历史来源 |
|---|---|---|---|
| N-15 | [回撤放量收阳](n15_pullback_volume.md) | `n15_pullback_volume` | InvMABT52 |
| N-16 | [缩量与 MA5 连续走弱](n16_shrinking_ma5.md) | `n16_shrinking_ma5` | ReverseMABULLV5 |
| N-17 | [回撤放量与缩量走弱双条件并集](n17_pullback_or_shrinking_ma5.md) | `n17_pullback_or_shrinking_ma5` | DxMhV1V2Merge、DxZtV1V2Merge、DxMhV3 |
| N-18 | [七日内均线新转多](n18_ma_alignment.md) | `n18_ma_alignment` | MHZTV1 |
| N-19 | [一板断板观察](n19_one_limit_break.md) | `n19_one_limit_break` | Zt1To2Over |
| N-20 | [二连板断板观察](n20_two_limit_break.md) | `n20_two_limit_break` | Zt2To3Over |
| N-21 | [三连板断板观察](n21_three_limit_break.md) | `n21_three_limit_break` | Zt3To4Over |
| N-22 | [动量反转与低波动低量四因子](n22_four_factor.md) | `n22_four_factor` | MultiFactorV1 |

三条断板路各自修正跳日，取最小合格 j。j 至 j+n−1 全部 U，紧邻前日 j+n 非 U 且 r<6%，0 至 j−1 全部非 U 且 r<6%。各日均使用当日条件。以上排序是新设计，旧日池没有给出相同排序。P8 缺历史 14:50 快照与当时题材成员，P9 缺评分生产公式及题材版本，均 data_blocked，不用收盘数据替代盘中数据，不计作零分通路。

## 6. 开发与产物验收

1. 评审通过后先无标签核验本地日线及快照哈希、有效日期、量价一致性、日期及证券映射、历史状态可见性、单位和限价。逐日记录原始分母、逐项拒绝数、可用数及覆盖率。无法验证的条件不得静默删除。源异常与真实空池分别记录。
2. 复用 CsvDataSource 和现有按日数据接口，每条通路独立实现 `src/recall/recall_<route>.py`、`config/recall_<route>.json` 和 `tests/test_recall_<route>.py`。各自提供 create_factor(params, name)，独立管理版本和发布状态。禁止通过 variant 切换八路或读取其他策略产物选股。流水线调度归 src/backtest/recall_pipeline。业务模块不自行落报告、加载基线或标签。禁止根目录脚本、跨项目 import、硬编码本机路径及每路复制一套运行器。
3. 测试用合成行情覆盖除权、节假日、停牌缺口、状态公告、涨停舍入、断板偏移、市值缺失、子池超额、零方差、同分、空池和重复键。历史截断、追加未来、篡改未来行情和状态后，要求截至 T 的分数、顺序、股票集合及文件哈希一致。禁止生成阶段读取收益矩阵和 v2。按项目规范运行 pytest、compileall、Ruff 格式及静态检查。
4. 生成前冻结配置、代码、日期、日历、源文件哈希、版本、随机种子及检验族。每路分配独立 run_id，保留独立文件和 route_manifest.json，日文件写后复核哈希，最后写 recall/manifest.json。空池仍写表头。只在冻结完成后关联标准库，标签缺失不得补选。独立文件不附带 recall_target。
5. 输出遵循 [召回流水线](../RECALL_PIPELINE.md)。运行根为 `output/recall_pipeline/<route>/<run_id>/`，所有下列路径相对此根。不得写入 Hermes、数据源或覆盖已发布目录。

| 内容 | 相对路径 |
|---|---|
| 每路每日 CSV | `recall/holdings/<route>/YYYYMMDD.csv`，date、symbol、factor、factor_status、factor_version、score、rank、side |
| 路由与阶段清单 | `recall/route_manifest.json`、`recall/manifest.json` |
| 统一报告 | `evaluations/recall_report.html` 及同目录 recall_report.json、recall_report.csv，evaluation_id 与输入指纹见 JSON |

<a id="code-comments"></a>

### 源码中文注释验收

N-15 至 N-22 每个策略脚本都要能单独读懂。用户打开 Python 文件就能了解这条通路选什么股票、怎样入池、怎样决定先后，无需先查需求编号或其他文档。

- 文件开头用中文文档字符串写出策略名称、选股直觉、信号时点、输入字段和单位、逐步入池条件、排序公式与方向、同分规则、每日上限。附一个带数字的入选或排除例子，标明哪些值属于今天、昨天和更早交易日。
- 在计算函数旁解释参数、返回值、窗口起止、是否包含信号日、价格复权基准。关键公式附近写明各变量的业务含义、百分比与小数换算、为什么排除缺失或异常样本。解释哪些条件防止引用未来信息。
- 断板策略画出按交易日排列的连板和断板区间。双条件策略说明先取完整集合再去重截断。四因子策略说明标准化范围、各项正负号及权重。只讲当前文件真实执行的规则，不能把研究假设写成已验证收益。
- 单元测试用中文说明被验证的场景及预期结果。用测试复核文件开头的数字示例。变更阈值、窗口、分数或入池条件时，同步更新注释、测试和详细设计。

<a id="evaluation"></a>

## 7. 九路增量评价和结论规则

只读 `output/recall_pipeline/baseline_catalog/2000_2025/routes/<route>/`，按发布配置顺序验证九路 manifest、版本、逐日哈希。baseline-check 已通过九路各 1,212 日，成熟评价日另计。缺失即列明并停止比较，不重算基线。候选冻结后，将九路已校验的逐路 CSV 按原目录结构只读映射或逐字节复制到送评运行的 recall/holdings 下，再复核哈希和日期。每次比较九路与九路加一条，八路不打包。使用统一 multi_route_metrics，include_joint=False，种子 20261219。2021–2025 为历史研究，v2 来自 `output/evaluation_datasets/recall_rank_targets/v2/`。复核送评、有效、达标、命中分母，分别报告日均和微平均。保留事件簇诊断，随机命中与调整后 Recall 方向不同时说明每日目标数权重影响。自然扩容去重 B=500，未登记替换，不调用 F51 或排序、仓位、账户模块。

- 报告单路、九路和合并 Precision、Recall、F1、Lift、填充率、独有数量及命中、独有精度与 Lift、截断前后规模、等量随机扩容的命中、Recall 和 F1 优势及按日配对区块 95% 区间、逐年和 252 日滚动结果。
- 五日收益分别列全部候选、命中候选、评价池及各自有效观测数。五日相关性表逐路列 IC、ICIR、RankIC、RankICIR、两种相关性有效日、年化收益、最大回撤、夏普、年化波动率和收益有效日。另列标准全池、事后命中池两行，参考分统一用截至 T 的 ADV20。按召回报告规范核验 HTML、CSV、JSON 同口径，未定义填 NA 并注明原因。重叠五日收益仅供召回诊断。
- 八路随机命中优势主检验用 Holm 控制家族错误率 5%，缺测按 p=1。合并精度或 Recall 不升、独有 Lift≤1、随机命中或 F1 优势区间下限不为正、主检验未通过，均不推进。年度反转、空池和样本不足单列。历史通过仍需独立验证。含负面结果同步到[三期清单](DEMAND_P3.md)、[效果汇总](SUMMARY.md)和变更记录。

## 8. 实际运行与复核

[八路结果](SUMMARY.md)按新增通路分别评估。配置相互独立。以 N-20 为例，先冻结，第二条命令使用第一步返回的 READY 目录。批量时 --routes 后可列出多份相同输入口径的配置，最多四条同时生成候选。评价进程各自只读本次冻结文件和已发布九路快照。

```powershell
$env:PYTHONPATH = 'src'
.venv/Scripts/python -m backtest.recall_pipeline daily-freeze --config config/recall_pipeline.local.json --routes config/recall_n20_two_limit_break.json
.venv/Scripts/python -m backtest.recall_pipeline daily-evaluate --config config/recall_n20_two_limit_break.json --daily-run output/recall_pipeline/n20_two_limit_break/757e389602dde8ae
```

- [批量入口](../../src/backtest/recall_pipeline/daily_routes.py) 使用 CsvDataSource 的证券清单，按日线转换清单的交易日将同一批本地 CSV 对齐成只读数组，避免为每路反复构造 Bar。状态变更只向后生效，停牌依据缺行情和无成交过滤。限价采用主板规则及参考前收重建，未逐日取得官方限价和独立的特殊状态证明。没有读取 QMT 或 Hermes 候选。
- 3,357 个历史主板代码，剔除缺日、状态及价格问题后，N-15 至 N-17 因快照缺少有效流通市值，进一步排除 680,093 个股票日（19.00%）。转换器对缺少 PE TTM 的记录也跳过，缺口可能与盈利情况相关。未用后续市值回填。其他五路不按市值过滤。
- 20251225、26、29、30、31 未成熟。无预定义事件簇。各路运行目录下的 recall/coverage.csv 保存逐日拒绝数。统一报告的区间使用 20 日移动区块、2,000 次、种子 20261219。汇总表另按同一随机抽样对每日相对随机命中差做零假设中心化，单侧 p=(1+重采样均值减原均值不小于原均值的次数)/2001，八路按 p 从小到大依次乘以剩余检验数，再取截至本位的最大值并截在 1。校正结果用于本批研究，不改变历史冻结规则。
## N-15、N-17、N-18 的早期历史复验

本批每次只向正式九路追加一条，沿用 0.1.0 公式、70 日资格窗口、单路最多 100 只和代码升序破同分规则。合并去重后按路序轮询最多 800 只，随后 F51 v1.0.0 最多 500 只。排序和仓位管理不参与。前文原始 B=500 召回试验仅作历史记录。

2016-01-04 至 2020-12-31 共 1,218 日。最后五日只供结果成熟，信号截止 2020-12-24。使用本地 `pit_r21_independent_2016_2020_v2` 日线和状态，2015 年预热。ST 状态只向后延续。N-15 和 N-17 读取 `pit_valuation_2016_2020/fundamentals`，按本地 PIT 分区的下一交易日生效，缺失不补。N-18 不按市值过滤。供应商历史修订链尚未验证。

分别冻结三路每日候选、十路并集和 F51 输出再关联 v2。F51 从空历史开始，前 20 日沿用原回退规则。逐日核对已发布九路的模型分数、Top100、F34 和 F51 导出。两项检验各按三路做 Holm 校正，合并层检验相对等量随机扩容的命中优势，融合层检验相对九路 F51 的配对净增命中。移动区块 20 日，2,000 次，种子分别为 20261219 和 20261229。三路在 2021–2025 选出，早期区间用于跨期复验。九路和融合规则曾使用该区间，未获得全流程独立前向证据。
