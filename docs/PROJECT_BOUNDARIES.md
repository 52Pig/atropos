# 跨项目职责边界

Atropos 是推理和回测项目。股票关联关系与 Word2Vec 的完整链路由 `quant_etl`、`Hephaestus-Forge` 和 Atropos 协作完成。后续开发必须遵守下面的边界。

| 项目 | 负责内容 | 输入 | 输出 |
| --- | --- | --- | --- |
| `quant_etl` | PIT 数据读取、成员审计、事件篮子和训练数据视图 | PIT 行情、题材成员、交易日历 | 数据集、manifest、审计报告 |
| `Hephaestus-Forge` | 数据加载、模型训练和部署格式导出 | `quant_etl` 数据集和 manifest | checkpoint、ONNX、TensorRT Engine、训练报告 |
| `Atropos` | Word2Vec 研究期向量推理、Engine 推理、候选生成和回测报告 | 词向量文件或 Engine、推理输入、PIT 回测行情 | 推理结果、候选结果、回测报告 |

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

Atropos 的模型输入必须带有以下信息。研究期词向量文件使用 `vector_file`，生产 Engine 使用 `engine_path`：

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

每个推理或回测运行至少记录：

```text
engine_fingerprint
inference_input_fingerprint
market_input_fingerprint
backtest_config_version
evaluation_version
run_id
```

报告必须能追溯到具体 Engine、具体输入快照和具体回测配置。仅有候选文件或指标摘要不能视为完整交付。

## 开发规则

新增推理或回测能力放在现有 `src/recall/`、`src/ranker/`、`src/backtest/recall_pipeline/` 或其对应共享层。不要在 Atropos 根目录创建训练脚本、模型 checkpoint 目录或数据目录。Atropos 的标准 backtest 命令不能启动训练子进程。

数据生产和模型训练边界见 [ARCHITECTURE.md](ARCHITECTURE.md) 与 [AGENT_GUIDE.md](AGENT_GUIDE.md)。
