# 跨项目职责边界

本规范适用于所有阶段、模型和版本，包括召回、排序、仓位、执行、研究脚本、测试、工具和自动化。开发前确认职责归属，评审时核对代码落点、数据来源、产物所有者与读写权限。需求文档只能细化这些约束。跨项目工作拆分到各自仓库，通过版本化文件和清单交接。

| 项目 | 负责内容 | 输入 | 输出 |
| --- | --- | --- | --- |
| `quant_etl` | 原始数据解析、PIT 审计、训练样本、训练与推理特征生产及数据验收 | 市场数据、日历、授权的池快照及标准标签引用 | 验收数据集、特征字典、manifest、审计报告 |
| `Hephaestus-Forge` | 已验收数据加载、训练与验证、模型参数管理和部署格式导出 | `quant_etl` 数据集和 manifest | checkpoint、ONNX、TensorRT Engine、训练报告 |
| `Atropos` | 推理、召回、排序、仓位、仿真、标准评价标签与报告 | 发布的 Engine、推理特征、PIT 行情或兼容预测文件 | 候选、排名、持仓、成交、净值、分阶段评价 |

## 通用交接与评审

各项目的新运行产物只写本仓库根目录的 `output/`，不进入 Git。外部原始数据和既有历史目录不迁移。消费方按本机配置只读指定版本的清单，核对文件哈希与验收状态，不向生产方目录写入。[排序一期交付表](ranker/DELIVERY.md)规定各项目的具体路径。

- quant_etl 负责可复用数据产品。Atropos 可以在决策时点内计算策略信号和应用已冻结的特征变换，不在回测代码中另建训练样本流水线。
- Forge 在训练段拟合变换，管理 checkpoint，负责 ONNX、TensorRT Engine 导出和一致性验证。Atropos 只消费发布产物，保留已有外部预测文件模式。
- 每项开发核对四点。谁生成输入，何时可用，谁能写产物，如何复现及验证。发现越界先调整实现归属。上游产物只读，训练标签和事后评价结果不得回流当日决策。
- 各阶段独立验收。召回报告评候选池，排序报告评固定池内的分数、Top N 和交易结果。共享行情、日历与回测引擎，不共用阶段结论。

## 交接示例

[排序模型](ranker/README.md)从已合并的每日股票池开始。Atropos 提供冻结的池成员和标准标签引用，quant_etl 产出训练样本及同口径推理特征，Hephaestus-Forge 负责训练并依次导出 ONNX 和 TensorRT Engine。Atropos 仅加载发布的 Engine 与无标签输入，生成全池评分和 Top N，执行交易回放与离线评价。此设计扩展现有外部预测文件模式，不改变训练边界。下文词向量专用字段仅适用于对应模型。

一期由 Atropos 冻结历史池，Hep 只读成员索引做[专项训练与同池验证](ranker/TRAINING.md#一期两阶段验收)。quant_etl 继续交付独立全市场样本。

## Atropos 负责的内容

- 研究期可以直接加载 Forge 发布的词向量文件，并校验模型版本、词表、维度和文件 fingerprint。生产推理加载 TensorRT Engine，并校验数据集 fingerprint、模型版本和推理配置。
- 在统一的回测运行时中读取推理输入和 PIT 行情，执行模型推理、候选生成、交易约束、成本和回测报告。
- 记录 Engine fingerprint、推理输入 fingerprint、行情输入 fingerprint、回测配置和报告版本。
- 维护回测结果、评估标准和发布门禁。推理结果不能被解释为训练结果，回测报告不能替代数据审计。

## Atropos 不负责的内容

- 不读取 `quant_etl` 原始数据并临时拼接训练事件。
- 不启动 Word2Vec 或其他模型训练，不加载训练 checkpoint，不负责 ONNX 或 TensorRT Engine 导出。研究期可以读取已发布的词向量文件做推理。
- 不修改 `quant_etl` 数据集、Forge checkpoint 或模型发布清单。
- 不使用当前题材成员名单回填历史，不绕过 PIT、输入 fingerprint 或模型版本校验。

## 上游交接契约

按模型类型校验下列字段。数据、模型和特征版本必须可追溯。Engine 使用 engine_path 与 engine_sha256，词向量文件使用 vector_file 与 vector_sha256，词表版本仅适用于有词表的模型。

```text
model_family
model_version
engine_path
engine_sha256
vector_file
vector_sha256
dataset_version
dataset_fingerprint
feature_schema_version
vocabulary_version
export_config
```

Engine 缺少清单、哈希不匹配、词表或特征 schema 不匹配时，推理和回测必须停止并输出结构化错误。

## 下游报告契约

每个推理或回测运行记录下列信息。无 Engine 的规则策略或外部预测模式显式标记不适用并保存实际策略或预测文件指纹。

```text
engine_fingerprint
inference_input_fingerprint
market_input_fingerprint
backtest_config_version
evaluation_version
run_id
```

报告必须能追溯到实际模型或策略、输入快照和回测配置。仅有候选文件或指标摘要不能视为完整交付。

## 开发规则

新增推理或回测能力放在现有 `src/recall/`、`src/ranker/`、`src/backtest/recall_pipeline/` 或其对应共享层。不要在 Atropos 根目录创建训练脚本、模型 checkpoint 目录或数据目录。Atropos 的标准 backtest 命令不能启动训练子进程。

数据生产和模型训练边界见 [ARCHITECTURE.md](ARCHITECTURE.md) 与 [AGENT_GUIDE.md](AGENT_GUIDE.md)。
