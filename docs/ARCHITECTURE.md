# Atropos 架构说明

[排序一期文件流](ranker/DELIVERY.md)从 quant_etl 全市场样本开始。Hep 读取版本根 `manifest.json` 并发布模型，历史回测按日投影无标签视图。Atropos 提供冻结历史池供 Hep 专项训练，推理时将当日名单映射到全市场行，结果写入 `output/rank_pipeline/{model_id}/runs/{run_id}/rank/`。下文 `output/recall_pipeline/` 描述既有联合流水线。

> 文档状态：当前实现基线  
> 适用范围：`D:\software\atropos` 中的回测、外部数据校验、三阶段因子研究、交易模拟和结果报告。

## 1. 系统定位

Atropos 是一个面向中国 A 股策略的本地事件驱动回测系统。它把行情、预测和配置转换成可复现的历史模拟结果，负责：

- 行情与预测读取、校验和时间可用性检查；
- 策略生命周期、信号和目标仓位；
- 订单、成交、交易成本、滑点、涨跌停、停牌和 T+1；
- 组合现金、持仓、结算、风险限制和检查点恢复；
- 性能统计、JSON 结果和 HTML 报告。

`src/backtest/recall_pipeline/` 还提供一条独立可重跑的研究流水线。它把单因子评估、选股排序和仓位分配拆成三个文件交接阶段。每个阶段都复用同一套行情接口、回测引擎、broker、成交模型、成本模型和风险限制。研究流水线与回测、因子计算和模型消费端保持在同一代码库，减少跨项目的版本和 schema 协调。

召回与排序共享的未来收益评价标签生成逻辑也属于研究编排层。CLI 位于 `src/backtest/build_evaluation_dataset.py`，v1 与 v2 的构建实现分别位于 `src/backtest/recall_pipeline/evaluation_dataset.py` 和 `evaluation_v2.py`。它们在策略结果生成之外读取 PIT 派生数据和离线参考缓存，将版本化标签写入项目级 `output/evaluation_datasets/recall_rank_targets/<版本>/`，仅供离线评估消费。候选和标签的比较结果写入对应 recall run 的 `evaluations/<evaluation_id>/`，与共享标签数据分开保存。

按[项目级职责](PROJECT_BOUNDARIES.md)，quant_etl 生产样本与特征，Hephaestus-Forge 训练、验证并导出模型。Atropos 负责推理与回测，兼容外部预测文件，不启动训练或加载训练检查点。保留在 `archive/legacy_scripts/research/training/` 中的脚本是历史研究材料，不是 Atropos 的标准训练入口。

## 2. 架构目标

| 目标 | 实现方式 |
| --- | --- |
| 可复现 | 配置、输入数据、预测时点和运行元数据构成运行契约 |
| 可验证 | 运行前校验配置、数据覆盖和预测时间边界 |
| 可替换 | 数据源、填充模型和策略通过明确的接口连接 |
| 可维护 | 应用层统一组装运行时，领域模块不读取命令行参数 |
| 防止前视偏差 | 预测可用时间和订单成交时间由数据源、引擎和执行层共同约束 |
| 研究阶段可独立重跑 | 阶段一、阶段二和阶段三通过带校验的每日文件交接 |
| 研究结果可审计 | 每阶段记录配置、输入数据、代码、上游阶段和产物校验值 |
| 兼容现有任务 | 保留 `import atropos`、`python -m backtest`、`python run.py` 等入口 |
| 训练边界清晰 | quant_etl 生产数据，Forge 训练导出，Atropos 推理回测 |

## 3. 系统上下文图

```mermaid
flowchart LR
    user[研究人员 / Agent]
    etl[quant_etl<br/>样本与特征]
    hf[Hephaestus-Forge<br/>训练与模型导出]
    market[(本地行情数据)]
    pred[(外部预测文件)]
    atropos[Atropos<br/>事件驱动回测系统]
    research[因子研究流水线<br/>阶段一 / 阶段二 / 阶段三]
    output[(output/end_to_end_backtests/ 完整策略回测结果)]
    research_output[(output/recall_pipeline/ 研究产物)]
    consumer[外部运维任务<br/>分数文件消费者]

    user -->|配置、启动、检查| atropos
    etl -->|已验收样本| hf
    etl -->|推理特征| atropos
    hf -->|发布模型| atropos
    market -->|CSV 行情| atropos
    pred -->|点时可用的预测| atropos
    atropos -->|JSON、HTML、指标| output
    market -->|可配置行情目录| research
    user -->|研究配置、阶段命令| research
    research -->|共享回测运行时| atropos
    research -->|每日文件、manifest、净值和成交| research_output
    atropos -->|导出分数文件| consumer
```

### 系统边界

- **Atropos 内部**：配置、数据适配、验证、策略、组合、执行、风险、引擎和报告。
- **外部输入**：市场数据、预测文件、板块数据、公司行为数据和检查点。
- **外部系统**：quant_etl、Hephaestus-Forge、Windows 任务计划、人工研究流程和分数消费方。
- **不属于当前系统**：真实券商下单、账户凭据管理和在线训练服务。

## 4. 容器与模块图

```mermaid
flowchart TB
    cli[CLI<br/>backtest.run / backtest.__main__]
    app[Use cases<br/>backtest/application/]
    cfg[Run configuration<br/>backtest/config.py]
    data[Market data and predictions<br/>market_data/]
    recall[Candidate generation<br/>recall/]
    ranker[Stock ranking<br/>ranker/]
    engine[Simulation lifecycle<br/>engine/]
    portfolio[Positions and allocation<br/>portfolio/]
    execution[Orders, fills and costs<br/>execution/]
    reporting[Metrics and reports<br/>backtest/application/]
    research[Stage orchestration<br/>backtest/recall_pipeline/]
    assets[(config/、external data paths、output/)]

    cli --> app
    app --> cfg
    app --> data
    app --> recall
    app --> ranker
    app --> portfolio
    app --> engine
    app --> execution
    app --> reporting
    cli --> research
    research --> cfg
    research --> data
    research --> recall
    research --> ranker
    research --> portfolio
    research --> app
    cfg --> assets
    data --> assets
    engine --> portfolio
    engine --> execution
    engine --> completed[已完成的运行结果]
    completed --> reporting
    research --> research_artifacts[每日候选、评分、仓位和 manifest]
    research_artifacts --> research_backtest[阶段回测结果]
    research_backtest --> reporting
```

### 模块依赖与结果流

```mermaid
flowchart LR
    cli[CLI 适配器] --> application[应用服务 / 组合根]
    application --> domain[用例与领域接口]
    application --> adapters[具体适配器 / 工厂组装]
    adapters -. 实现领域端口 .-> domain
    strategy[策略] --> factor[因子]
    research[研究流水线] --> factor
    research --> stage1[阶段一文件]
    stage1 --> stage2[阶段二评分文件]
    stage2 --> stage3[阶段三仓位文件]
    stage3 --> application
    engine[引擎] --> completed[完成后的运行结果]
    completed --> reporting[指标与报告]
```

实线表示调用或模块依赖，虚线表示适配器实现领域端口；引擎到报告服务的箭头表示结果流，不表示报告服务反向依赖引擎。

1. CLI 负责参数解析和退出码，不负责组装 broker 或报告。
2. 应用层负责把配置转换成完整运行时，是唯一组合根。
3. 引擎通过接口和上下文协作，不解析 CLI、不发现机器路径、不写用户报告。
4. 策略表达交易意图，不直接改现金、持仓或成交记录。
5. 执行层集中实现成交与市场规则；回测应用中的指标与报告逻辑只消费已完成结果。
6. 研究流水线只负责生成研究输入和目标仓位，阶段回测仍经过应用层和统一运行时。

## 5. 回测时序图

```mermaid
sequenceDiagram
    autonumber
    actor U as 用户 / 调度任务
    participant C as CLI
    participant A as 应用服务
    participant F as 运行时工厂
    participant V as 输入验证
    participant E as BacktestEngine
    participant D as DataSource
    participant S as Strategy
    participant B as SimulatedBroker
    participant P as Portfolio
    participant R as 结果写入

    U->>C: 传入 config/*.json
    C->>A: run_backtest(config)
    A->>V: 加载并校验预测时点
    V-->>A: 预测数据已加载
    A->>F: build_runtime(config)
    F-->>A: 数据、组合、broker、引擎、风险模型
    A->>V: 校验行情覆盖
    V-->>A: 行情校验报告
    A->>E: 注入策略并运行
    loop 每个交易日
        E->>P: 应用开盘前生效的公司行为
        E->>B: 尝试成交之前交易日提交的订单
        B->>P: 更新成交、现金和可用持仓
        E->>D: 读取当日行情
        D-->>E: 标准化 Bar 与市场事件
        E->>S: 发送生命周期事件
        S->>B: 提交订单意图
        B->>B: 校验资金、手数、T+1、价格限制、成本和参与率
        E->>P: 结算、更新组合、执行风险检查
    end
    E-->>A: 返回 context 和 results
    A->>R: 按配置写入 JSON / HTML
    R-->>U: 返回结果路径和运行摘要
```

### 单个交易日的事件顺序

1. 应用当日开盘前生效的公司行为。
2. 用当日行情尝试成交之前交易日留下的待处理订单。
3. 发布市场数据，让满足时点条件的策略评估。
4. broker 校验并接收策略提交的订单。
5. 应用结算、组合更新、风险检查和检查点策略。

`after_close` 预测只能在收盘数据可见后参与评估，其订单必须等待后续可成交时点。预测时点由配置和预测数据源共同定义，不能在策略中临时改写。

## 6. 配置与数据流

```mermaid
flowchart LR
    json[config/*.json] --> resolve[路径解析与配置校验]
    market[行情 CSV] --> validate[行情验证]
    predictions[预测 CSV / 推理结果] --> timing[预测时点验证]
    resolve --> runtime[运行时组装]
    validate --> runtime
    timing --> runtime
    runtime --> simulation[事件驱动模拟]
    checkpoint[可选 checkpoint] --> reconcile[恢复与一致性校验]
    reconcile --> simulation
    simulation --> result[NAV / 交易 / 运行元数据]
    result --> jsonout[output/end_to_end_backtests/*.json]
    result --> htmlout[output/end_to_end_backtests/*.html]

    factor_config[config/recall_pipeline*.json] --> research_config[研究配置校验]
    research_market[每只股票一个日线 CSV] --> research_data[面板缓存与点时读取]
    research_config --> research_pipeline[三阶段研究流水线]
    research_data --> research_pipeline
    research_pipeline --> research_files[output/recall_pipeline/<pipeline>/<run>/]
    research_pipeline --> runtime
```

- JSON 中的相对路径以该 JSON 文件所在目录为基准；绝对路径保持不变。
- `BacktestConfig.fingerprint()` 标识影响仿真结果的配置；输出目录、报告开关和 checkpoint 输出路径不改变仿真 fingerprint。
- 本地行情、预测、模型、日志、checkpoint 和报告是输入或产物，不是代码整理对象。
- 保留历史结果时，应为新运行指定独立的输出目录。

## 7. 模块职责

| 模块 | 职责 | 不应承担的职责 |
| --- | --- | --- |
| `backtest/` | 配置、用例组装、CLI 和跨阶段编排 | 保存行情、预测或回测结果 |
| `market_data/` | 行情和预测接口、CSV 读取、输入校验 | 生成订单或修改组合 |
| `engine/` | 事件顺序、时钟、上下文和主循环 | 解析 CLI 或发现机器路径 |
| `execution/` | 订单、成交、滑点、成本和 A 股规则 | 选择投资标的 |
| `backtest/application/` | 绩效指标、绘图和报告 | 修改仿真状态 |
| `recall/metrics.py` | IC、RankIC、分组收益和因子衰减评价 | 生成订单或修改组合 |
| 外部数据路径 | 行情、预测、模型和数据质量输入，由配置显式指定 | 保存回测产物 |
| `recall/` | 阶段一召回因子，每个策略脚本独立 | 负责交易执行 |
| `ranker/` | 阶段二股票打分和排序模型 | 生成因子信号 |
| `portfolio/` | 现金、持仓、仓位分配、结算和仓位状态 | 解析供应商 CSV |
| `portfolio/risk_limits.py` | 持仓、行业、杠杆限制，由回测引擎在下单和结算时检查 | 加载行情文件 |
| `engine/strategy.py` | 引擎接入生命周期和交易意图接口 | 实现召回或排序算法 |
| `backtest/recall_pipeline/` | 三阶段编排、指标、文件交接和阶段回测 | 训练模型或绕过统一运行时 |
| `archive/legacy_scripts/` | 保留旧回测、数据和研究脚本 | 仅供追溯，不是维护中的命令入口 |

## 8. 端口与适配器

核心接口是可替换边界：

- `DataSource`：提供标准化行情、交易日、股票池和可选元数据；
- `PredictionDataSource`：提供按日期和股票索引的预测及时间元数据；
- `Strategy`：接收生命周期事件并输出交易意图；
- `FillModel`：根据可成交订单和行情生成成交；
- `SimulatedBroker`：执行订单有效性、资金、手数、T+1、涨跌停和参与率限制；
- `BacktestContext`：承载引擎参与者共享的运行状态。
- `PointInTimeDataSource`：为自定义因子提供按信号日期限制的数据视图，拒绝读取信号日之后的日期。
- `ArtifactManifest`：记录阶段配置、数据、代码、上游阶段和输出文件的指纹。

新增数据供应商或成交模型时，优先实现这些边界；不要让策略解析供应商 CSV，也不要让引擎依赖某个预测项目的目录结构。

## 9. 状态、检查点与恢复

组合、broker、策略、NAV 和运行元数据会在模拟期间变化。引擎负责生命周期和检查点序列化：

1. 按当前配置组装完整依赖；
2. 加载检查点；
3. 对组合与 broker 的状态做一致性校验；
4. 校验通过后继续运行；
5. 每个引擎实例只运行一次，新模拟创建新的 runtime。

恢复失败时应停止并报告差异，不能静默修正现金、持仓或订单。

## 10. 命令与脚本分类

| 位置 | 用途 | 状态 |
| --- | --- | --- |
| `src/backtest/run.py` | 稳定 CLI | 受支持入口 |
| `src/backtest/model_backtest.py` | 模型回测 CLI 适配器 | 受支持入口 |
| `archive/legacy_scripts/` | 旧回测、数据转换和研究试验 | 保留参考，不是生产接口 |

标准回测优先使用 `python -m backtest` 和配置文件。维护中的 runner 应复用 `application.factory`；历史实验可以保留旧参数和本地假设，但必须位于分类目录并标明用途。

## 11. 架构变更门槛

改变以下内容时，必须同时补充针对性测试和 `docs/CHANGELOG.md`：

- 预测时间、缺失预测策略或前视偏差保护；
- 订单可成交时点、填充价格、滑点或交易成本；
- T+1、涨跌停、停牌、公司行为或参与率；
- 路径解析、配置 fingerprint、检查点兼容性；
- 标准 CLI、脚本目录或外部调度入口。
- 研究阶段文件 schema、manifest 校验或阶段之间的输入输出边界；
- 因子历史窗口、标签生成或外部数据格式与复权语义。

约束详见 [架构约束](ARCHITECTURE_CONSTRAINTS.md)，配置详见 [配置契约](CONFIGURATION.md)，开发流程详见 [开发指南](DEVELOPMENT.md)。

## 12. 演进方向

- 将仍在使用的策略 runner 逐步迁移到应用服务和声明式配置；
- 将可复用逻辑从历史脚本提取到 `src/backtest/`，不改变历史数据；
- 用配置或环境设置替换机器专用默认路径，并维持迁移期兼容；
- 确认调度任务迁移后，再单独移除根目录兼容 shim；
- 为历史结果补充来源和运行元数据，而不是删除本地研究产物。


## 13. 三阶段因子研究架构

### 13.1 现有运行方式

独立因子研究流程位于 `src/backtest/recall_pipeline/`。
执行入口按阶段命名为 `python -m backtest.run_recall`、`python -m backtest.run_rank` 和 `python -m backtest.run_portfolio`。需要按顺序运行全部阶段或查询状态时，使用 `python -m backtest.recall_pipeline all|status`。结果保存在 `output/recall_pipeline/<pipeline>/<run>/recall|rank|portfolio/`。

```text
配置的数据源
  -> 阶段一：每日因子持仓、IC/RankIC/ICIR 和因子冗余
  -> 阶段二：每日候选股票评分和 Top-N
  -> 阶段三：每日股票仓位和明确的现金仓位
  -> 统一 application.factory 运行时进行各阶段组合回测
```

阶段一不依赖阶段二和阶段三，可以单独运行。正式因子与探索因子都进行阶段一评估和单因子回测。每个因子记录生命周期状态和定义指纹。正式因子还必须带版本和审核记录，并生成发布包。阶段二默认只读取已发布因子，也可通过配置显式选择探索因子进行下游实验。阶段二读取阶段一前会验证 `manifest.json` 和每日文件校验值，阶段三对阶段二执行同样的验证。每组组合结果都经过标准事件引擎、broker、成交模型、成本模型、T+1 和风险配置。每次阶段回测完成时自动生成对应因子或模型版本的网页报告，报告作为阶段 manifest 校验的正式产物。

`run_manifest.json` 是本次运行的总索引，记录因子和策略配置、持仓模型参数、代码指纹、Git commit、数据快照及各阶段 manifest 校验值。各阶段的 `manifest.json` 继续保存阶段级配置、输入文件 SHA-256 和产物校验值。输出根目录为仓库级 `/output/`，已加入 Git 忽略规则，不和源代码一起提交。

研究、策略消费端和回测运行时留在同一仓库，保证一次 run 可复现，问题定位可以直接回看上游阶段文件，schema 演进由同一 CI 验证，并用离线文件交接完成编排。当前没有在线服务调用需求，因此保持模块化代码和阶段 manifest，不拆分成多个服务项目。

研究流水线当前直接支持每只股票一个 CSV 文件的日线数据。按交易日保存的 PIT
JSON Lines 数据通过 `backtest.prepare_recall_market` 和 `market_data.prepare_pit_daily`
转换为真实价格日线及独立后复权系数，再将派生目录配置为 `data_root`。转换清单保存
输入 SHA-256，研究输出默认位于 `output/recall_pipeline/`。

`factor_catalog.json` 保存各因子状态、版本、定义指纹和阶段一结果。正式因子的
`factor_release.json` 将评审证据和本次数据、代码、回测快照绑定在一起。算法、参数或
数据时点含义发生变化时，要创建新的正式版本。团队应将发布包归档到受控的因子注册表。

### 13.2 计划拆出的召回融合层

现有联合流水线在 Stage 2 评分前轮询截断。新设计沿用三个阶段编号，在 Stage 1 与 Stage 2 之间增加独立的 `fusion` 文件交接。以下为目标结构，当前命令仍按 13.1 执行。

```mermaid
flowchart LR
    A["并行召回 1 … N"] --> B["逐路每日独立名单"]
    B --> C["融合 · 统一身份、去重、预算选择"]
    C --> D["冻结候选池及来源证据"]
    D --> E["排序 · Top N"]
    E --> F["仓位管理"]
    D --> G["隔离的融合评价"]
    H["成熟 v2 标签"] --> G
```

同日各路按清单交齐后再融合。融合层从已有名单重放，排序绑定指定池及哈希。变更预算只需生成新池和下游结果，变更排序模型可直接复用同一池。评价结果不反向改写候选。详见[融合设计](recall_fusion/README.md)、[迁移验收](recall_fusion/IMPLEMENTATION.md)和[实验计划](recall_fusion/EXPERIMENTS.md)。

## 14. 时间边界与无未来函数设计

因子研究的时间契约是：

1. 因子信号只能读取信号日及以前的行情和点时元数据。
2. 阶段一在收盘后生成每日候选文件。
3. 目标仓位订单由统一引擎在后续交易日的可成交时点处理，示例配置使用次日开盘。
4. 未来收益矩阵只用于阶段一的评价指标，不会写入阶段一候选、阶段二评分或阶段三仓位。
5. 自定义因子通过 `PointInTimeDataSource` 读取数据，读取信号日之后的日期会失败。
6. 外部数据文件的复权因子、基本面回填和历史股票池仍需要独立审计。代码可以限制访问日期，不能替外部生产过程证明字段当时已经发布。

修改上述时间语义时，必须补充前视偏差回归测试、更新 `ARCHITECTURE_CONSTRAINTS.md`
和 `CHANGELOG.md`，并重新检查阶段回测结果。
