# Atropos 使用手册

本文面向第一次运行 Atropos 因子研究流程的研究人员，说明从准备数据到查看结果的完整路径。项目同时支持标准预测回测和三阶段因子研究。本文重点介绍三阶段因子研究。

## 0. 项目输入一览

| 使用路径 | 必需输入 | 可选输入 |
| --- | --- | --- |
| 三阶段因子研究 | 每只股票一个日线 CSV，包含基准指数文件 | 点时板块、ST、停牌、上市/退市元数据，数据质量排除，公司行为 |
| 标准预测回测 | 外部日线行情 CSV、外部预测 CSV、预测可用时间字段 | 板块、公司行为、数据质量排除 |
| 模型训练 | 不属于 Atropos 标准回测流程 | 由 Hephaestus-Forge 负责特征、训练和模型产物 |

研究阶段一的 `factors` 只决定因子计算。阶段二和阶段三的默认模型不需要训练文件。外部模型或额外输入必须在配置和 manifest 中留下明确版本和文件指纹。

## 1. 你需要准备什么

运行因子研究前需要准备：

1. Python 3.9 或更高版本。
2. Atropos 项目代码。
3. 每只股票一个 CSV 文件的日线行情目录。
4. 一个指数 CSV 文件作为基准，配置示例使用 `000300`。
5. 一份本地 JSON 配置文件。

安装开发依赖：

```powershell
cd D:\software\atropos
New-Item -ItemType Directory -Force output\build | Out-Null
python -m pip install -e ".[dev]"
```

报告绘图和研究扩展可以安装对应 extras：

```powershell
New-Item -ItemType Directory -Force output\build | Out-Null
python -m pip install -e ".[dev,reports,research]"
```

## 2. 行情文件格式

因子研究命令目前通过 `CsvDataSource` 读取每只股票一个 CSV 文件。文件名作为股票代码，文件至少包含：

```csv
date,open,high,low,close,volume,amount,adj_factor
2025-01-02,10.00,10.20,9.90,10.10,1000000,10050000,1.0
```

字段约定如下：

| 字段 | 含义 |
| --- | --- |
| `date` | 交易日 |
| `open`、`high`、`low`、`close` | 日线 OHLC |
| `volume` | 成交量，单位由 `volume_unit` 指定 |
| `amount` | 成交额 |
| `adj_factor` | 累计复权因子，具体方向必须和数据生产过程一致 |

`price_adjustment` 为 `raw` 时，因子计算会用 `close * adj_factor` 得到可比较的复权收盘价，交易成交仍使用原始 OHLC。`price_adjustment` 为 `adjusted` 时，数据源认为 OHLC 已经完成复权，不能再次乘因子。配置和源文件必须采用同一约定。

### PIT JSON 数据

`D:\tool\dataset\source_data\quant_data\point-in-time` 下的交易日 JSON Lines 先通过 `python -m backtest.prepare_recall_market` 转成日线输入。转换代码位于 `src/market_data/prepare_pit_daily.py`。历史 PIT 分钟数组的顺序是时间、开盘、收盘、最高、最低、成交量、成交额。转换时从后复权分钟价除以当日 `adjustment_weight` 还原真实价格，系数单独保存在 `adj_factor`；成交量从手转成股，成交额从万元转成元。

```powershell
python -m backtest.prepare_recall_market --input D:\tool\dataset\source_data\quant_data\point-in-time --benchmark-input D:\tool\dataset\index_data\tdx\index_daily\000300_SH.jsonl.gz --output output\recall_pipeline\pit_momentum_2021_2025 --start 2020-01-01 --end 2025-12-31
```

输出含 `daily_market/`、`point_in_time_status.csv`、输入 SHA-256 清单和转换日志。已有非空日线目录会拒绝追加写入，重跑应使用独立输出目录。回测配置引用 `daily_market/`，使用 `price_adjustment=raw` 和 `volume_unit=shares`。预热从 2020 年开始，绩效评价从 2021 年开始。运行前后检查以下项目。

- 分钟数据到日线 OHLCV 的聚合；
- 成交量和成交额单位换算；
- 后复权因子与价格方向验证；
- 交易日、股票代码和指数文件对齐；
- `after_close`、`next_trading_day_or_later` 等可用时点审计。

当前代码已经提供因子计算所需的点时访问限制，但不会替外部转换过程证明原始数据没有回填或未来修订。转换结果完成验证后，再接入每只股票一个 CSV 的目录。

### 生成召回与排序共享的标准评价数据

共享标签位于 `output/evaluation_datasets/recall_rank_targets/v2/`，仅保存 `manifest.json`、`daily_summary.csv` 和 `labels/YYYYMM.csv`。生成步骤见[因子研究流程](RECALL_PIPELINE.md)。v2 使用次日最高价至第五日收盘的复权收益，超过 3% 且通过进出检查才达标。未知和未成熟样本不参与评价。旧 v1 标签已退役，历史报告保留原始版本信息。

召回或排序运行必须先独立生成候选/预测文件，离线评价器之后才读取这份标签集。禁止策略推理代码读取 `recall_target`、`rank_target` 或未来收益。

### 对照标准标签评价策略

阶段一单路上限 150、多路去重上限 800、融合上限 500。历史 Top 100 可按 `recall_target` 评价 Recall、Precision、Lift、候选 5 日收益及其相对共同池的超额；同时统计 Top 100 对当日 `rank_target` 前 20 名的覆盖。阶段二默认选出 Top 100，仍按原标准同时报告 5 日收益达标命中和 `rank_target` 覆盖。评价器只在候选/预测产物已经生成后运行：

```powershell
python -m backtest.recall_pipeline.label_evaluation --recall-dir <run目录>\recall --dataset-root output\evaluation_datasets\recall_rank_targets\v2 --rank-dir <run目录>\rank
```

省略 `--rank-dir` 时只评价召回策略。结果默认写到对应召回运行的 `<run目录>/evaluations/<evaluation_id>/`，包含总览 `summary.csv`、逐日 `daily_metrics.csv`、HTML 报告和输入/输出校验清单。总览还列出各路独立回测与沪深 300 的年化收益、最大回撤和波动指标。

## 3. 创建本地配置

不要直接修改示例配置。复制一份本地配置，项目已忽略 `config/*.local.json`：

```powershell
Copy-Item config\recall_pipeline.example.json config\recall_pipeline.local.json
```

至少检查以下字段：

```json
{
  "start_date": "2021-01-01",
  "end_date": "2025-12-31",
  "benchmark": "000300",
  "data_root": "D:/path/to/daily_csv",
  "price_adjustment": "raw",
  "volume_unit": "shares",
  "fill_model": "next_open",
  "recall_pipeline": {
    "output_root": "../output/recall_pipeline",
    "factors": [],
    "forward_horizons": [1, 5, 10, 20],
    "factor_quantile": 0.2,
    "selection_factor_scope": "published",
    "minimum_listing_sessions": 20,
    "candidate_per_factor": 100,
    "max_merged_candidates": 800,
    "top_n": 100,
    "maximum_position_weight": 0.05,
    "target_invested_weight": 0.95
  }
}
```

相对路径以 JSON 配置文件所在目录为基准。建议第一次运行保留 `fill_model=next_open`，这表示收盘后形成的信号在下一交易日开盘尝试成交。

参考配置中包含已正式登记的 `momentum_60_skip_1`、R-18 OLS 和 R-10 `r10_trend_band` 因子。R-18 OLS 与 R-10 趋势带配置需要指向本机 PIT 分钟数据目录。若只做探索，应将对应因子状态设为 `exploratory` 并移除 release 记录。阶段二默认只读取正式发布因子。

## 4. 运行顺序

先看命令帮助：

```powershell
python -m backtest.recall_pipeline --help
```

阶段一同时评估正式因子和探索因子，并生成单因子回测：

```powershell
python -m backtest.run_recall --config config\recall_pipeline.local.json
```

因子通过评审并发布后，阶段二默认读取正式因子的高分候选并排序：

```powershell
python -m backtest.run_rank --config config\recall_pipeline.local.json
```

阶段三读取阶段二的 Top-N 结果并生成仓位：

```powershell
python -m backtest.run_portfolio --config config\recall_pipeline.local.json
```

配置中存在正式因子时，可以按顺序全部运行：

```powershell
python -m backtest.recall_pipeline all --config config\recall_pipeline.local.json
```

查看阶段状态：

```powershell
python -m backtest.recall_pipeline status --config config\recall_pipeline.local.json
```

只刷新一个阶段：

```powershell
python -m backtest.run_rank --config config\recall_pipeline.local.json --force
```

刷新阶段一会同时删除依赖它的阶段二和阶段三产物。修改行情、因子参数、成本或回测区间会产生新的 `run_id`。只改阶段二的模型、Top-N 或 `selection_factor_scope` 时，使用 `run_rank --force` 重建阶段二和阶段三。

运行目录的 `run_manifest.json` 汇总各阶段配置、因子和策略/持仓模型参数、输入文件 SHA-256、代码指纹、Git commit 与工作树状态（本次代码有 Git 元数据时）和每个阶段 manifest 的校验值。阶段 manifest 同时记录各自输出文件的 SHA-256。代码 fingerprint 会在无 Git 元数据的工作目录继续提供文件级源码标识，Git commit 缺失会明确记为 `null`。

仓库根目录 `/output/` 已由 `.gitignore` 排除。如果本地仓库过去已经提交过 `output/` 文件，忽略规则不会自动取消跟踪。在有 Git 元数据的工作副本中，可以用 `git rm -r --cached --ignore-unmatch output` 仅从 Git 索引移除，保留本地文件，再提交索引变更。

## 5. 三个阶段分别做什么

### 阶段一：因子评估

阶段一可在 `recall_pipeline.neutralization` 中选择市值或行业中性化，默认 `none`。可选值为 `market_cap`、`industry`、`market_cap_and_industry`。处理针对每个信号日的横截面，对预处理后的因子分数做 OLS 回归并用残差排序，阶段一指标、持仓文件和回测使用同一组残差分数。

中性化暴露通过 `sector_data_path` 指向的点时元数据 CSV 提供。文件需要包含 `symbol`、`date`，以及对应的 `industry`（或 `sector`）、`market_cap` 列。`date` 是该行数据开始生效的日期，可选 `effective_to` 是结束日期。市值必须为正数。启用中性化后，股票缺少所需暴露会停止运行并指出缺失股票，不能用当前静态行业或市值代替历史点时值。详细格式见[阶段一中性化说明](RECALL_PIPELINE.md#阶段一中性化)。

每天收盘后，对当日可交易股票计算正式因子和探索因子的分数，写出高分组、低分组和单因子回测。阶段一还计算未来 `1/5/10/20` 个交易期的标签，用于统计因子预测能力。状态和版本会记录在每日持仓、回测摘要和因子目录清单中。

重点输出：

```text
recall/holdings/<factor>/<YYYYMMDD>.csv
recall/factor_metrics.json
recall/factor_daily_metrics.csv
recall/factor_correlation.csv
recall/factor_correlation_matrix.csv
recall/factor_rank_correlation_matrix.csv
recall/redundant_factors.json
recall/backtests/<factor>/long/backtest.json
recall/backtests/<factor>/bottom/backtest.json
recall/factor_catalog.json
recall/published/<factor>/<version>/factor_release.json
recall/report.html
recall/reports/factors/<factor>/<version>/report.html
```

阶段一完成时会自动生成报告目录和每个因子版本的网页报告。阶段二和阶段三也会在各自目录写出 `report.html` 和按模型版本归档的网页报告。策略与沪深300的区间收益、年化收益、最大回撤、年化波动和 Sharpe 都会展示，网页以同一坐标轴绘制策略净值、沪深300净值和策略回撤。无需在 JSON 中启用报告开关，也不需要手动运行报告命令。报告被记录在对应阶段的 `manifest.json` 中。

因子版本报告另有预测指标表，展示每个 `forward_horizons` 的 IC、RankIC、ICIR、胜率、分组未来收益、多空价差诊断和观测数。指标来自阶段一 `factor_metrics.json`，网页只负责展示，不会重新计算因子结果。

阶段一默认用 1 日横截面平均 IC ≥ 0.5 作为通过标记，配置项为 `ic_acceptance_horizon` 和 `ic_acceptance_threshold`。它是回测后的筛选标准，不改变因子选股。因子依赖的点时字段缺失时，报告会显示缺失字段并标记为不可评估。

### 探索因子

探索因子只需写出因子定义和状态：

```json
{
  "type": "Momentum",
  "name": "momentum_20_skip_1_candidate",
  "params": {"days": 20, "skip_recent": 1},
  "status": "exploratory"
}
```

探索期间可以调整实现和参数。阶段一每次运行都会保存定义指纹、评价指标、冗余分析和单因子回测。没有 `status` 的旧配置默认按探索状态处理。

### 正式因子发布

发布前应评审因子逻辑和数据时点、IC/RankIC 跨期表现、冗余、样本外或滚动区间稳定性、交易成本后的净值和回撤以及异常数据处理。系统没有设置一个适用于所有因子的固定收益率门槛。评审通过后填写版本和审核证据：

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

正式状态必须包含版本、发布日期、审核人和证据，否则配置校验失败。修改参数或实现要创建新版本并重新评审。发布包保存在 `recall/published/<因子名>/<版本>/factor_release.json`，其中包含定义指纹、评审记录、指标、单因子回测、行情指纹和代码指纹。如果 `evidence` 引用本地评审文件，将该文件加入 `recall_pipeline.external_inputs`，使其内容进入数据指纹。团队应将发布包归档到受控的正式因子目录或注册表。

### 阶段二：选股模型

阶段二默认只读取正式因子的 `side=long` 候选。相同股票可以来自多个正式因子，默认模型对它获得的因子 z-score 求平均，再按分数排序并保留 Top-N。探索因子不会自动混入正式选股。

重点输出：

```text
rank/predictions/<YYYYMMDD>.csv
rank/daily_summary.csv
rank/model.json
rank/backtest/backtest.json
```

`selection_factor_scope` 可显式改成 `exploratory` 或 `all`，用于研究下游影响。实际输入因子和状态记录在 `rank/model.json`，实验结果仍保留探索标记。默认排序器是透明的可复现基线，不是训练模型。需要换成模型时，应实现 `score(factor_scores)` 接口，并把模型版本、参数和输入文件写入配置或模型产物。

阶段二网页报告位于 `rank/report.html`，详情按 `rank/reports/ranker/<模型名>/<版本>/report.html` 归档。

上述路径适用于既有流水线。[排序一期独立报告](ranker/REPORT_SCHEMA.md)计划从 `output/rank_pipeline/{model_id}/runs/{run_id}/rank/report.html` 打开。新克隆的仓库不含运行数据，须本地生成或恢复已核验的版本。

### 阶段三：仓位模型

阶段三读取阶段二标记为 `selected=true` 的股票和评分。默认模型用 softmax 将分数转换成仓位，遵守单股上限，剩余部分写入 `CASH`。

重点输出：

```text
portfolio/allocations/<YYYYMMDD>.csv
portfolio/daily_summary.csv
portfolio/model.json
portfolio/backtest/backtest.json
```

每天所有股票仓位和现金仓位之和必须等于 1。回测使用这些目标仓位，不允许模型直接修改现金或持仓。

阶段三网页报告位于 `portfolio/report.html`，详情按 `portfolio/reports/portfolio/<模型名>/<版本>/report.html` 归档。

## 6. 如何看阶段一指标

`factor_metrics.json` 中每个因子按预测期分别有以下指标：

- `IC`：因子分数与未来收益的 Pearson 相关系数。
- `RankIC`：因子排名与未来收益排名的相关系数。
- `ICIR`：IC 均值除以 IC 样本标准差，用来观察 IC 的稳定性。
- `long_top`：高分组未来收益的样本均值、中位数和正收益比例。
- `long_bottom`：低分组未来收益的样本均值、中位数和正收益比例。
- `long_short_spread_diagnostic`：高分组减低分组的未来收益差。
- `short_bottom_directional_diagnostic`：把低分组收益取反的方向诊断，不表示执行融券卖空。

预测期标签可能重叠。例如 20 日标签每天都会覆盖未来 20 个交易日，所以不能把这些标签当成每日组合收益直接复利或年化。真正的年化收益、Sharpe、最大回撤和净值必须查看 `backtests/.../backtest.json` 与 `nav.csv`。

因子相关性在共同可评分股票和共同日期上计算。`exact_duplicate=true` 表示分数或排名完全重复，`highly_redundant=true` 表示排名相关性达到配置阈值。冗余报告用于筛选因子，不会自动删除任何因子。

## 7. 无未来函数规则

这套流程遵守以下时序：

```text
T 日收盘前：只能读取 T 日及以前已经出现的数据
T 日收盘后：计算 T 日因子并写出持仓文件
T+1 日开盘：按照 fill_model 尝试成交 T 日信号
T+1 日收盘：结算、更新净值和检查风险
```

代码层面的保护包括：

1. 内置因子只使用信号日及以前的面板数据。
2. 自定义因子通过 `PointInTimeDataSource` 访问数据，读取信号日之后的日期会抛出错误。
3. 未来收益矩阵只进入阶段一诊断；共享标准标签由独立离线评价器在召回/排序产物生成后读取，不传给排序推理或仓位分配。
4. 回测引擎先处理前一交易日订单，再调用收盘后策略逻辑。
5. `TargetWeightStrategy` 会记录信号时间和成交时间，发现同日或更早成交会失败。

输入数据仍然需要独立审计。后复权因子是否使用未来公司行动、基本面是否回填、股票池是否包含未来上市信息，都属于数据源生产过程，不能只靠回测代码推断。每次正式运行都应保留 `manifest.json`，用它记录输入文件校验和、代码指纹和配置指纹。

## 8. 结果和复现

默认结果目录：

```text
output/recall_pipeline/<pipeline_id>/<run_id>/
```

其中：

- `cache/market_panel.npy`：标准化行情面板缓存。
- `recall/`：单因子结果。
- `rank/`：选股结果。
- `portfolio/`：仓位结果。
- `manifest.json`：每阶段的输入、配置、代码和产物校验信息。

相同阶段一配置、输入文件和代码会复用同一个运行身份。修改行情或阶段一设置会得到新的运行目录。阶段二专属设置变化时，现有阶段产物会被判定为过期，需要使用 `run_rank --force` 重建。缓存可以删除，删除后程序会从行情文件重新生成。

## 9. 常见问题

### 阶段二提示阶段一过期

先运行：

```powershell
python -m backtest.run_recall --config config\recall_pipeline.local.json
```

如果确实要重建阶段一，使用 `--force`，然后重新运行阶段二。

### 结果没有成交

检查股票是否有下一交易日行情、成交量是否大于 0、价格是否触及涨跌停、目标权重是否低于最小一手金额，以及 `max_participation_rate` 是否过小。

### 结果很平或只有早期成交

先查看 `fills.csv`、`benchmark_coverage`、每日行情覆盖和 `timing_violations`。不要先修改信号时点。缺少后续行情、股票代码不一致、指数文件不完整和成交约束都可能造成这种现象。

### 为什么不能直接把 PIT JSON 配置成 `data_root`

当前适配器按股票 CSV 文件读取，PIT JSON 是按交易日的 JSON Lines。两种格式的字段结构、单位和复权语义不同。先完成有审计记录的转换，再运行阶段一。

## 10. 开发和验证

修改代码后，在项目根目录执行：

```powershell
python -m pytest -q
python -m compileall -q src scripts
python -m ruff format --check .
.\.venv\Scripts\python.exe -m ruff check src/backtest src/engine src/execution src/market_data src/recall src/ranker src/portfolio src/utils tests
python -m backtest.recall_pipeline --help
```

涉及数据可用时间、因子窗口、成交时间、价格复权、成本、T+1 或公司行为时，必须增加针对性的回归测试，并更新架构约束、设计决策或变更记录。

## 相关文档

- [架构说明](ARCHITECTURE.md)
- [架构约束](ARCHITECTURE_CONSTRAINTS.md)
- [配置契约](CONFIGURATION.md)
- [因子研究流程](RECALL_PIPELINE.md)
- [开发指南](DEVELOPMENT.md)
- [变更记录](CHANGELOG.md)
