# 因子研究流程使用说明

本页路径属于联合流水线。排序一期使用 [Atropos 冻结池与独立运行目录](ranker/DELIVERY.md)，召回阶段只导出排序前成员和来源信息，不写模型训练包或独立排序报告。

本文解释三阶段因子研究程序的输入、运行顺序、结果文件和时间边界。它适合第一次使用这套流程的研究人员。

评估一条通道能否在固定候选预算下提高达标股覆盖率时，请使用[召回策略效果考核与评估明细](RECALL_EVALUATION.md)中的增量召回率和评审模板。

第一次使用请先阅读[使用手册](USER_GUIDE.md)，理解安装、数据准备和常见问题。架构边界见[架构说明](ARCHITECTURE.md)，不可违反的时序和数据契约见[架构约束](ARCHITECTURE_CONSTRAINTS.md)。

## 先看整体流程

```text
每日行情文件
    ↓
阶段一：逐因子计算、选出高分和低分股票、评估因子
    ↓ 每日因子候选文件
阶段二：合并候选股票并打分，选出 Top-N
    ↓ 每日选股评分文件
阶段三：把选股评分转换成股票仓位和现金比例
    ↓ 每日仓位文件
三个阶段各自通过 Atropos 回测引擎，产出净值、成交和统计结果
```

阶段之间只通过文件交接。只改选股方法时可以单独重跑阶段二和三，不必重算因子。每个阶段都保存配置、输入数据和上游阶段的指纹，以及输出文件的校验值。相同输入和代码会得到相同的运行目录。

## 基线召回候选契约

每条召回路由独立保存自己的每日候选文件，不把多路候选预先合并成一个不可追溯的基线文件。路由目录至少包含：

```text
recall/holdings/<route_name>/<YYYYMMDD>.csv
recall/route_manifest.json
```

`route_manifest.json` 记录路由名称、版本、状态、信号日期范围、输入数据指纹、配置指纹和每日候选文件哈希。`status` 只描述发布状态，例如 `exploratory` 或 `published`，不改变候选文件本身。候选文件必须保留 `symbol`、`score`、`rank`、`factor_version` 和信号日期。

研究任务使用单独的基线目录清单，例如：

```text
output/recall_pipeline/baseline_catalog/<period>/
  catalog.json
  routes/<route_name>/holdings/<YYYYMMDD>.csv
  routes/<route_name>/route_manifest.json
```

`catalog.json` 只登记当前基线路由及其独立目录、版本、状态和文件指纹。新策略研究启动时先读取 `catalog.json`，再逐路校验候选文件是否覆盖研究日期、哈希是否一致、manifest 是否完整。缺少任何登记基线路由、日期文件或校验信息时，任务必须报告缺失项并停止基线对比，不能自动重算基线，也不能把缺失路由静默当作空候选。

当前 Top150 目录为 `output/recall_pipeline/baseline_catalog/2000_2025_top150/`，按 `routes/<通路名>/holdings/YYYYMMDD.csv` 读取。原十路各 6,301 份独立日文件，覆盖 2000-01-04 至 2025-12-31。当前前九路之后为 [N-26 v0.36](recall/multitimeframe_breakout_retest.md) 和 [N-27 v0.3.0](recall/n27_residual_reversal.md)，仅覆盖 2021–2025，各有 1,212 份，之前的日期缺少该路输入。F334 1.0.0 使用发布清单中固定的原十路。N-08 补入 16 个年度模型，保留原 2016–2025 名单。各年仅用对应年度模型。原版逐路核验见 Top100 目录 `output/recall_pipeline/baseline_catalog/2000_2025/coverage_10_routes.md`。空池保留表头。校验子区间时只检查范围内的文件哈希，仍检查清单总数。

2000 年 R-21 用上年日线重建，详见 [R-21 数据限制](recall/same_month_limit_up_recall.md)。2026-12-29 起，2000–2025 全期可用的原八路中，最后两路为 H1 和 [N13-5258 Tail](recall/n13_5258_tail.md)。这两路、第九路 [N-08](recall/n08_lightgbm_recall.md) 和历史通路 [N-18](recall/n18_ma_alignment.md) 通过 `candidate_source=baseline_catalog` 复用逐日独立文件。正式名单按配置读取，禁止按目录枚举。N-18 已撤下但保留历史发布文件。N-27 每日最多 10 只，其他通路最多 150 只，合并去重上限 800 只，F334 输出上限 500 只。F334 回放仅覆盖 2021–2025。

配置中使用 `baseline_catalog_root` 指向该目录。可先单独执行：

```powershell
python -m backtest.recall_pipeline baseline-check --config config/recall_pipeline.local.json
```

该命令只读取和校验各路已冻结文件，不生成候选、不运行基线、不读取未来标签。成功时返回 `status=validated`。失败时返回缺失路由、缺失日期、manifest 错误或 checksum 不一致的具体列表。

新召回策略只生成自己的 `routes/<new_route>/` 输出。基线候选只在最终评估合并阶段读取，用于自然扩容、独有候选和 B=500 对比。基线生成和新策略生成的时间、代码及输入指纹分别记录，避免把基线重算结果混入新增策略证据。

阶段二目前使用“入选因子的 z-score 等权平均”作为演示排序器。阶段三目前使用“分数 softmax 后按单股上限分配”作为演示仓位器。这两个基线都不是训练好的预测模型，也不会自动训练模型。

阶段一同时评估探索中因子和正式发布因子。因子配置的 `status` 默认为 `exploratory`。正式因子必须提供版本和评审记录。阶段二默认只消费正式因子，探索因子只有在 `selection_factor_scope` 显式设为 `exploratory` 或 `all` 时才会用于阶段二、三的试验。

## 数据要求和时间约定

当前 `python -m backtest.recall_pipeline` 命令通过 `CsvDataSource` 读取**每只股票一个 CSV 文件**，至少包含以下列：

```text
date,open,high,low,close,volume,amount,adj_factor
```

`data_root` 应指向这些 CSV 所在的外部目录。示例配置指向 `D:/tool/dataset/csv_data`，运行前应确认实际路径存在，并检查 `price_adjustment` 与 CSV 中价格、复权因子的实际含义一致。行情文件和预测文件不存放在项目根目录下。

`D:\tool\dataset\source_data\quant_data\point-in-time` 按交易日保存 JSON Lines 行情。使用 `python -m backtest.prepare_recall_market` 先准备每股日线，具体命令见使用手册。转换器按时间、开盘、收盘、最高、最低的分钟列顺序聚合，从后复权价还原真实 OHLC 并保留当日复权系数，同时校验元数据 OHLC、成交量/金额和沪深300交易日历。转换产物及输入校验清单写入 `output/`。

召回因子可选读取 PIT 基本面紧凑快照，配置 `point_in_time_fundamentals_path` 指向 `output/` 下的快照目录。生成命令沿用 PIT 转换入口：`.venv\Scripts\python.exe -m backtest.prepare_recall_market --input D:\tool\dataset\source_data\quant_data\point-in-time --benchmark-input D:\tool\dataset\index_data\tdx\index_daily\000300_SH.jsonl.gz --output output\recall_pipeline\pit_valuation_2021_2025\fundamentals --start 2020-01-01 --end 2025-12-31 --fundamentals-only`。它只提取 `post_close.circ_mv`（流通市值）和 `post_close.pe_ttm`，流通市值从亿元换算成人民币，并将交易日 D 的收盘字段标记为下一观察交易日可用。PB MRQ 从 `historical_reference_path` 指定的 Eastmoney 历史分区取上一交易日快照。两个来源的 manifest 都需加入 `recall_pipeline.external_inputs`，其哈希会绑定本次运行。

PIT 字段自带 `daily_feature_availability=next_trading_day_or_later`。研究流水线按上一交易日收盘数据计算信号，避免将当天收盘后字段用于当天决策。数据源标注供应商修订历史尚未验证，所以这一步保证的是按记录日期滞后一交易日读取，不能证明供应商从未回填修订。

阶段一的信号定义为当日收盘后计算。回测引擎先处理前一日提交的订单，再观察当日行情；当日收盘后产生的订单只能在后续交易日成交。默认示例使用次日开盘成交。不要把当日收盘后才生成的因子分数拿去按当日开盘或当日收盘成交。

内置技术因子只用信号日及以前的行情。未来收益用于阶段一因子诊断和召回/排序产物生成后的离线命中评价，不会写入候选文件，也不会作为阶段二排序推理或阶段三仓位分配的输入。自定义因子收到按信号日期限制的数据源，通过标准数据接口请求更晚日期会报错。自定义代码不应绕过接口读取底层对象或文件。

召回与排序共用的离线标签由 `backtest.build_evaluation_dataset` 生成。已有 v1 命令保留收盘到收盘口径。新研究显式指定 `--version v2`，把次日最高价作为压力情景买价，第五日收盘作为退出参考价。详见[评价口径](RECALL_EVALUATION.md)。生成器和评价程序在策略推理之外运行。

### 生成 v2 标准标签

下面的命令读取本地已转换的 PIT 行情目录及只读参考缓存。输出目录已存在时会拒绝覆盖。复算时指定新的 `--output`，两个评价命令的 `--dataset-root` 也需指向该目录。

```powershell
.\.venv\Scripts\python.exe -m backtest.build_evaluation_dataset --version v2 --input output/recall_pipeline/pit_momentum_2021_2025 --references D:/tool/dataset/source_data/tushare/minute_history_dependencies --start 2021-01-01 --end 2025-12-31 --timeout-seconds 480
```

- `--input` 需要转换清单、真实日线及复权权重、沪深 300 日历和 ST 状态变更记录。三个日期来源必须一致。状态从记录生效日向后沿用，上市满 20 个交易日后才入池。缺上市日期、风险状态或有效信号日价格的样本单列。为计算成交额诊断，预留至少 19 个交易日历史。
- `--references` 读取本地 Tushare 响应缓存 `trade_cal`、`stock_basic`、`bse_mapping`、`stk_limit` 的 JSON.GZ 文件。仅取身份、日历、上市日期及每日限价。北交所新旧代码合并，同日行情冲突即停止。评价器将历史候选映射到同一证券，标签文件仍保留信号日行情中的代码。
- 价格限制优先使用逐日数据。缺失时按板块、日期、风险状态和参考价估算，分位四舍五入。仅在复权权重不变时才用相邻前收补缺。前五个上市交易日及北交所开市前不作常规限价估算。特殊复牌、退市整理及临时交易规则仍需核验。
- `output/evaluation_datasets/recall_rank_targets/v2/` 内的 `labels/YYYYMM.csv` 存逐股结果，`daily_summary.csv` 区分未知、受阻和未成熟，`manifest.json` 记录输入指纹、别名与标签定义。整段行情在内存中处理，按已准备的行情区间控制规模。示例命令覆盖 2021 至 2025 年。现有标准库已补齐 2000 至 2020 年，早期日线采用 PIT 收盘后元数据，上市年龄用上证指数历史交易日延伸。策略评估结果独立存放在 `<run目录>/evaluations/<评价ID>/`。

代码只能约束输入访问时间，无法替外部数据文件证明“当时已经可用”。如果数据源含有回填修订、未来公司行动调整值，或无法确认的发布时间，需先确认数据定义和可用时点，才能声称整个回测严格无未来数据。

## 第一次运行

在 PowerShell 中从项目目录复制一份本地配置。`*.local.json` 文件已加入 Git 忽略规则：

```powershell
Copy-Item config\recall_pipeline.example.json config\recall_pipeline.local.json
```

编辑 `config\recall_pipeline.local.json`，至少检查这些字段：

- `start_date` 和 `end_date`：回测起止日期。
- `data_root`：每只股票一个 CSV 的日线目录。
- `price_adjustment`：源 CSV OHLC 是否需要乘以 `adj_factor`。
- `benchmark`：基准指数代码，默认示例为 `000300`。
- `recall_pipeline.factors`：需要评估的因子和参数。
- `recall_pipeline.factor_workers`：阶段一并行计算因子的线程数，默认为 `4`，设为 `1` 可串行复现和排查。
- 每个因子条目的 `status`：`exploratory` 或 `published`。
- `recall_pipeline.selection_factor_scope`：阶段二使用正式因子、探索因子或两类因子的范围，默认只使用正式因子。
- `recall_pipeline.output_root`：阶段产物目录，默认位于项目 `output/recall_pipeline` 下。

新因子先标记为探索状态，并单独运行阶段一：

```powershell
python -m backtest.run_recall --config config\recall_pipeline.local.json
```

完成评审并将需要投入使用的因子发布后，再运行后续阶段：

```powershell
python -m backtest.run_rank --config config\recall_pipeline.local.json
python -m backtest.run_portfolio --config config\recall_pipeline.local.json
```

当配置中有正式因子时，可以按顺序运行全部阶段：

```powershell
python -m backtest.recall_pipeline all --config config\recall_pipeline.local.json
```

查看已有阶段的状态：

```powershell
python -m backtest.recall_pipeline status --config config\recall_pipeline.local.json
```

阶段二按[多路召回评估标准](RECALL_EVALUATION.md)合并 long 名单。默认每路最多 100 只，合并去重最多 800 只，融合后送入评分最多 500 只，评分后最多选 100 只。轮询按名次、通道名称升序取股。`rank/daily_summary.csv` 中 `merged_count` 为截断前去重数，`rank_input_count` 为实际评分输入数，`candidate_count` 为模型返回分数的股票数，`selected_count` 为最终选出数。

`--force` 会删除并重建所选阶段的产物；重建阶段一也会删除依赖它的阶段二、三结果。修改行情、阶段一因子定义或回测设置会产生新的运行目录。只修改阶段二选股模型、`max_merged_candidates`、`top_n` 或 `selection_factor_scope` 时，运行身份不变，使用 `run_rank --force` 重建阶段二和阶段三。运行状态命令也会校验并读取行情文件指纹，数据目录较大时需要等待。

## 阶段一看什么

阶段一对正式因子和探索因子分别进行横截面打分，保存每日高分组和低分组、统计和单因子组合回测。两类因子都可以做研究比较，但每日持仓、因子目录清单和回测摘要都会记录因子状态与版本。正式因子还会生成带版本的发布记录。输出包括：

- `factor_metrics.json`：按预测期汇总 IC、RankIC、ICIR 和分组未来收益。
- `factor_daily_metrics.csv`：按配置中最短预测期记录每日 IC、RankIC、高分组收益、低分组收益和多空价差；其他预测期在 `factor_metrics.json` 中查看。
- `factor_correlation.csv` 及两个矩阵文件：因子分数和因子排名的相关性。
- `redundant_factors.json`：完全相同或高度相关的因子对。
- `factor_catalog.json`：本次运行所有因子的状态、版本、定义指纹、指标和单因子回测。
- `published/<因子名>/<版本>/factor_release.json`：正式因子的发布记录、评审信息、指标、回测摘要及输入和代码指纹。
- `report.html`：阶段一报告目录，按因子名和因子版本链接每个因子的网页报告。
- `reports/factors/<因子名>/<版本>/report.html`：该因子版本的多头与低分组回测网页报告，包含沪深300对比、净值/回撤曲线和双方收益风险指标。

因子版本详情页还按 `1/5/10/20` 等预测期展示 IC 均值、IC 标准差、ICIR、IC 胜率、RankIC 均值、RankICIR、RankIC 胜率、高分组未来收益、低分组未来收益、多空价差诊断和观测数。具体预测期以配置中的 `forward_horizons` 为准。

可复用的横截面统计函数位于 `src/recall/metrics.py`。阶段一流水线把这些因子评价组织成每日文件和汇总产物的逻辑位于 `src/backtest/recall_pipeline/metrics.py`。回测收益和风险统计由 `src/backtest/application/` 提供，阶段报告由 `src/backtest/recall_pipeline/html_report.py` 自动生成。
- `holdings/<因子名>/<日期>.csv`：该因子当日选出的高分和低分股票。
- `backtests/<因子名>/<方向>/`：通过回测引擎运行的多头组合、净值曲线、成交和统计。

指标含义：

- **IC**：当日因子分数和未来收益的 Pearson 相关系数。
- **RankIC**：把分数和收益转成排名后计算的相关系数。
- **ICIR**：代码按 IC 均值除以 IC 标准差计算，不是年化收益，也没有乘 `sqrt(252)`。
- **分组未来收益**：每个信号日持有高分组或低分组到指定交易期后的收益。多个信号日的持有期会重叠，因此这里只报告样本均值、中位数和正收益比例，不把这些标签复利成年化净值。
- **低分组方向诊断**：反向低分组收益仅用于研究方向，不代表系统执行了融券卖空。
- **因子冗余**：比较同一日期、共同可评分股票上的因子值和排名。高度相关表示信号相似，不自动删除因子。
- **组合回测统计**：在有交易成本、涨跌停、成交约束和 T+1 规则的 Atropos 引擎里运行。收益率、年化收益、Sharpe、最大回撤应以这里的回测结果为准。

## 阶段二看什么

阶段二下游排序模型使用[独立的排序评价标准](ranker/EVALUATION.md)和[报告契约](ranker/REPORT_SCHEMA.md)。现有阶段概览仅作为入口。新增排序报告按此规范开发，召回报告仅评估上游候选。

阶段二默认只读取阶段一中 `status=published` 的因子每日高分候选，合并重复股票，按配置的选择模型排序，并保存每日评分、排名、来源因子和是否入选 Top-N。默认模型是候选因子 z-score 的等权平均。`selection_factor_scope` 可以显式改为 `exploratory` 或 `all`，用于阶段二、三的实验。实际进入选股的因子状态和版本写入 `rank/model.json`。没有任何符合范围的因子时，阶段二会报错，阶段一产物保留。

重点检查 `rank/predictions/<日期>.csv` 和 `rank/backtest/`。`rank/report.html` 按排序模型及模型版本链接网页报告。当前基线只做确定性合并排序，不拟合未来收益。

## 阶段三看什么

阶段三读取阶段二选中的股票和评分，计算每日股票权重，并显式写出现金权重。默认 softmax 模型把较高分映射为较大权重，同时遵守单股上限。阶段三另有一组按每日目标权重运行的回测结果。

重点检查 `portfolio/allocations/<日期>.csv` 和 `portfolio/backtest/`。`portfolio/report.html` 按仓位模型及模型版本链接网页报告。每个交易日股票权重与现金权重之和应为 1。

每次阶段回测都会自动生成网页报告，不需要配置开关或额外命令。阶段一以因子版本为单位，阶段二、三分别以排序模型和仓位模型版本为单位。报告文件会写入对应阶段目录，并列入该阶段 `manifest.json` 的产物校验。策略和沪深300均展示区间收益、年化收益、最大回撤、年化波动和 Sharpe；曲线将策略净值、沪深300净值和策略回撤绘制在同一坐标轴。

阶段一默认按 1 日预测期的横截面平均 IC ≥ 0.5 标记为通过。`ic_acceptance_horizon` 和 `ic_acceptance_threshold` 可在配置中显式修改。该门槛仅用于回测后的评估标记，不会参与信号计算。因子声明的输入字段若不在点时元数据中，报告会标记缺失字段并将 IC 判为不可通过，不会以空数据冒充通过。

## 结果目录

一次运行位于：

```text
output/recall_pipeline/<pipeline_id>/<run_id>/
```

目录内有 `recall/`、`rank/`、`portfolio/`。各阶段的 `manifest.json` 记录使用的配置、行情数据指纹、代码指纹、上游阶段指纹和产物校验和。`cache/market_panel.npy` 是本地行情面板缓存，不是研究结论。可以删除缓存后重跑，程序会从输入行情重新建立缓存。

阶段一的核心产物结构如下：

```text
recall/
  report.html
  reports/factors/<factor>/<version>/report.html
  holdings/<factor>/<YYYYMMDD>.csv
  factor_metrics.json
  factor_daily_metrics.csv
  factor_correlation.csv
  redundant_factors.json
  factor_catalog.json
  published/<factor>/<version>/factor_release.json
  backtests/<factor>/<long-or-bottom>/{backtest.json,nav.csv,fills.csv}
  manifest.json
rank/
  report.html
  reports/ranker/<model>/<version>/report.html
portfolio/
  report.html
  reports/portfolio/<model>/<version>/report.html
```

## 阶段一中性化

在 `recall_pipeline.neutralization` 中选择处理方式，默认值 `none` 保留原始因子分数。可选值为 `market_cap`、`industry` 和 `market_cap_and_industry`。中性化在每个信号日的横截面上对预处理后的因子分数做 OLS 回归，候选排序、IC/RankIC、相关性分析和阶段一回测统一使用回归残差。

市值与行业取自 `sector_data_path` 指向的点时元数据 CSV。至少使用 `symbol`、`date`、`industry`、`market_cap` 列，行业列也可命名为 `sector`，市值列也可命名为 `market_value` 或 `total_market_cap`。每行的 `date` 表示该记录开始可用的日期，允许用 `effective_to` 表示有效期结束。市值必须为正数。启用相应中性化时，任一候选股票缺少有效市值或行业都会报错，避免用不完整暴露静默产出结果。

```json
{
  "sector_data_path": "D:/path/to/point_in_time_exposures.csv",
  "recall_pipeline": {
    "neutralization": "market_cap_and_industry"
  }
}
```

该元数据文件会进入输入文件指纹，参数会进入阶段一配置指纹。必须确认元数据日期和字段值确实代表当时可得的信息。只提供当前行业或当前市值的静态文件不适合历史回测。

## 探索因子与正式因子

探索因子只需给出类型、名称、参数和状态：

```json
{
  "type": "Momentum",
  "name": "momentum_20_skip_1_candidate",
  "params": {"days": 20, "skip_recent": 1},
  "status": "exploratory"
}
```

探索期间可以调整实现和参数。每次阶段一运行都会记录定义指纹、IC/RankIC、相关性和单因子回测。旧配置缺少 `status` 时按 `exploratory` 处理，避免未审核因子直接进入正式选股。

正式发布前，应检查因子逻辑与数据时点、IC/RankIC 跨期表现、冗余、样本外或滚动区间稳定性、交易成本后的净值和回撤以及异常数据处理。项目不设通用的收益率或 IC 发布门槛，评审人需记录具体依据。

正式因子需要版本和评审记录：

```json
{
  "type": "Momentum",
  "name": "momentum_20_skip_1",
  "params": {"days": 20, "skip_recent": 1},
  "status": "published",
  "version": "1.0.0",
  "release": {
    "released_at": "2026-12-13",
    "approved_by": "审核人姓名",
    "evidence": "评审报告路径或编号"
  }
}
```

`published` 因子缺少版本、发布日期、审核人或证据时，配置校验会失败。修改定义或参数时应发布新版本并重新评审。每个运行快照的发布包位于 `recall/published/<因子名>/<版本>/factor_release.json`，包含定义指纹、评审记录、指标、回测、行情指纹和代码指纹。如果 `evidence` 引用本地评审文件，将其路径加入 `recall_pipeline.external_inputs`，把文件内容纳入数据指纹。团队应将发布包归档到受控的正式因子目录或注册表。

阶段二的 `selection_factor_scope` 可设为 `published`、`exploratory` 或 `all`，默认 `published`。使用探索因子进行下游试验时，需显式改配置，实验结果保留探索状态，不会自动改变因子发布状态。

## 当前边界

- CLI 内置行情适配器支持按股票拆分的日线 CSV。用户给出的交易日 JSON Lines PIT 数据还没有接入此流水线。
- `Size`、`ValueEP`、`ValueBP` 需要基本面数据；当前 CSV 适配器不提供这些历史基本面字段，不能仅把它们加进配置后就认为已正确回测。
- 阶段一的因子分析标签是收盘到未来收盘；实际交易组合由回测引擎根据配置的成交模型决定。
- 默认选股和仓位方法是透明、可复现的基线，不是预测模型，也不保证盈利。
- 结果会随行情数据、配置、因子实现或代码版本改变。查看 `manifest.json` 确认本次运行对应的输入。

## 分钟抛压召回研究

`sell_pressure_decay` 与 `sell_pressure_absorption` 曾通过单独的研究入口读取逐日 PIT 分钟 JSONL。命令按日期流式处理输入，每个信号日仅使用当日分钟数据和此前 20 个交易日历史基准。历史运行产物已清理，失败版本和准入结论保留在对应策略文档。

运行前需要 2021–2025 PIT 分区、本地 Tushare 参考缓存及已经生成的 v2 标签。首轮 Q 最低观测数预登记为 40/54，命令不读取标签来设阈值。先看 `q_valid_return_histogram.csv` 和 G0–G11 覆盖表，再看独立生成的标签评价报告。

```powershell
.\.venv\Scripts\python.exe -m backtest.sell_pressure_research `
  --input-root D:\tool\dataset\source_data\quant_data\point-in-time `
  --references D:\tool\dataset\source_data\tushare\minute_history_dependencies `
  --dataset-root output\evaluation_datasets\recall_rank_targets\v2 `
  --start 2021-01-01 --end 2025-12-31 `
  --min-valid-q-returns 40 --timeout-seconds 7200
```

完整区间约有 134 GiB 分钟分区。命令每 25 个交易日输出进度，并默认最多运行 7,200 秒。中断或超时会保留 `.building-*` 路径下的失败标记，不能把部分产物当作完成报告。

历史运行目录曾使用 `output/recall_pipeline/sell_pressure/runs/<run_id>/`，当前产物已清理：

| 文件 | 用途 |
|---|---|
| `recall/coverage_report.html` | 两路 G0–G11 每日有效分数、覆盖率及 500 分数填满 Top100 的天数 |
| `recall/gate_coverage_daily.csv`、`gate_coverage_summary.csv` | 逐日门槛计数和区间汇总 |
| `recall/q_valid_return_histogram.csv` | 早段、尾段有效收益观测数分布，不含未来收益 |
| `recall/data_quality_rejections.csv` | 分钟完整性、上市状态、限价等拒绝原因 |
| `recall/holdings/` | 两路主分数 D 及预登记 G11 排序对照的每日 Top100 候选 |
| `evaluations/<evaluation_id>/report.html` | 复用固定 v2 标签流程生成的 Precision、Recall、Lift 与收益诊断 |
| `recall/manifest.json` | 配置、PIT 分区、参考缓存、代码版本和全部阶段产物校验和 |

Top100 按当前统一规则从每日有效分数中取前 20%，最多 100 只；有效横截面不足 30 只时不生成候选。因此至少 500 只有效分数的日子才能填满 100 个名额。单路候选评价不等同于真实成交账户回测，标签报告中的收益只作为离线召回质量诊断。

2021–2025 的抛压门槛评估和 R-17 日内波动率评价均已完成，详细结果与准入结论已归档在对应召回策略文档和[效果汇总](recall/SUMMARY.md)中。旧的候选文件和 HTML/CSV 运行产物已从 `output` 清理。当前正式召回配置包含 `momentum_60_skip_1`、R-18 OLS v1.0.0 和用户批准的 R-10 `r10_trend_band` v0.4.0。R-10 趋势带是扩容候选，正式发布仍需持续独立样本外与数据污染监控。R-18 的自然扩容 Precision 低于动量基线，尚无 B=500 共同满额样本，完整证据见[R-18 研究页](recall/intraday_price_elasticity.md)。
