# Design decisions

This file records decisions that should not be re debated by each agent during
routine maintenance. A change that reverses one of these decisions should add
a new entry with its migration plan and compatibility impact.

## DD-001: `src` package layout

**Status:** accepted

The CLI and application package lives in `src/backtest/`. Shared runtime and
stage code live in their named top-level packages alongside it. Editable
installation is the supported way to import these packages from the project
directory. Root-level `run.py` and `config.py` shims remain for existing
Windows launch commands. The project-local `atropos/` launcher shim was retired
to avoid duplicating the project name in the directory tree.

## DD-002: Application composition root

**Status:** accepted

`src/backtest/application/` owns complete use cases and concrete dependency
assembly. `application.factory` centralizes the standard runtime and model
strategy construction. Lower layers expose behavior through interfaces and do
not know about CLI arguments or local project paths.

## DD-003: Event driven simulation

**Status:** accepted

`BacktestEngine` coordinates market data, pending fills, strategy decisions,
order submission, settlement, risk checks, and checkpoints through an event
lifecycle. A strategy emits intent; the broker decides whether and how an
order fills.

## DD-004: Explicit prediction timing

**Status:** accepted

Prediction availability is part of the input contract. `after_close`,
`before_open`, and the explicitly named legacy mode are not interchangeable.
The engine delays strategy consumption and fills according to that contract to
avoid look ahead.

## DD-005: Training is a separate project

**Status:** accepted

Under [project boundaries](PROJECT_BOUNDARIES.md), quant_etl supplies features and samples.
Hephaestus-Forge trains and exports models. Atropos owns inference and simulation
and supports external prediction exports. This keeps
online or research backtests from silently launching expensive or stateful
training work. The repository's retained `archive/legacy_scripts/research/training/` files
are historical experiments rather than the current training entry point.

## DD-006: Input data remains external

**Status:** accepted

Market data and model prediction exports remain in their producer-owned
external directories. Configurations record explicit paths, while generated
backtest and research artifacts remain under the Git-ignored `output/` tree.

## DD-007: Compatibility before retirement

**Status:** accepted

The installable package, `python -m backtest` after editable installation,
`python run.py`, and the public `backtest.run.run_backtest` import remain
supported. Directory or command renames must update launchers and
documentation together.

## DD-008: Historical scripts are isolated

**Status:** accepted

Repeatable supported commands live in the package CLI. One-off diagnostics
stay under `archive/legacy_scripts/` with a clear historical label. Reusable
behavior must move into the package and gain deterministic tests before
becoming a maintained command.

## DD-009: Backtest execution is simulated

**Status:** accepted

The package runtime uses `SimulatedBroker`. Operations scripts can export
prediction or score files for an external consumer, but Atropos does not treat
that as live order placement. A future live execution integration requires its
own review, credential handling, and operational controls.

## DD-010：研究流程分成三个可独立重跑的阶段

**状态：** accepted

因子计算、股票选择和仓位分配分别由阶段一、阶段二和阶段三负责。阶段之间使用带有配置、数据、代码、上游阶段和输出校验值的文件产物交接。阶段回测仍通过统一的 `application.factory` 和事件驱动运行时完成。

这个边界允许研究人员只刷新发生变化的阶段，也让每个阶段的输入、输出和回测结果可以单独审计。阶段二和阶段三的默认实现是可复现的基线模型，训练模型由外部系统提供并通过模型适配器接入。

## DD-011：因子信号采用收盘后可用、下一交易日执行的时间契约

**状态：** accepted

阶段一在交易日收盘后计算因子和候选股票。目标仓位订单交给统一引擎，由配置的成交模型在后续交易日处理，示例配置使用次日开盘。自定义因子通过按信号日限制的数据视图读取历史数据。未来收益矩阵只用于阶段一评价，不能成为后续阶段的输入。

这个契约与标准预测回测的 `after_close` 模式一致，防止因子、选股模型或仓位模型使用当时尚不可用的行情。外部行情文件的复权值、基本面和股票池仍需要数据生产方提供点时可用性说明。

## DD-012：探索因子和正式因子使用显式生命周期

**状态：** accepted

因子配置使用 `status=exploratory` 或 `status=published`。缺失状态的旧配置默认属于探索状态。正式状态需要不可变版本、发布日期、审核人和评审证据。阶段一同时运行两类因子，保存所有单因子分析和回测。阶段二默认只消费正式因子。研究人员可以通过 `selection_factor_scope` 显式选择探索因子或全部因子，进行隔离的下游实验。

每次阶段一运行会生成 `factor_catalog.json`。正式因子还会生成包含定义指纹、评审信息、指标、回测和数据/代码指纹的版本发布包。修改正式因子参数或实现时要递增版本并重新评审。程序校验发布记录完整性，不使用固定 IC 或收益阈值自动决定发布，正式因子目录的长期归档交由团队版本管理流程维护。

## DD-013：回测研究流水线与消费端保留在同一代码库

**状态：** accepted

单因子评估、选股、仓位管理和回测消费端都保留在 Atropos 仓库内，阶段之间用已版本化并校验的文件 schema 交接。Hephaestus-Forge 继续负责模型训练和模型生产。

这个安排有几项直接收益：

- 一次 run 可以记录因子版本、策略和持仓模型参数、代码 commit、数据快照及每个阶段的校验值。
- 第二阶段发现问题时，可以直接检查第一阶段的每日中间文件和回测报告。
- 因子输出 schema 演进时，生产方、消费方和离线 CI 可以在同一仓库一起修改和验证。
- 阶段使用文件产物编排，离线回测不需要跨仓库服务调用。
- 当前研究与回测没有在线服务需求，保留清楚的模块边界比过早拆成多个服务更省维护成本。

因子和阶段增加后，仍通过模块边界、每日产物和 manifest 保持职责清晰。

仓库根目录 `output/` 用于本地缓存和研究产物，明确由 `.gitignore` 排除。Git 版本控制保存产生这些输出的代码、配置模板和 schema 说明，输入快照与运行产物由 manifest 记录。
