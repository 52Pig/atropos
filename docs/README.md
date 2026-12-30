# 文档索引

[排序一期交付路径](ranker/DELIVERY.md)列出三个项目的本地输出、只读输入、版本和验收要求。

Agent 接手任务时，先阅读根目录的 [`AGENTS.md`](../AGENTS.md)。其中规定了
必须遵守的项目约束和推荐阅读顺序。

| 文档 | 用途 |
|---|---|
| [`AGENT_GUIDE.md`](AGENT_GUIDE.md) | Agent 接手、修改、验证和交接 |
| [`PROJECT_BOUNDARIES.md`](PROJECT_BOUNDARIES.md) | quant_etl、Hephaestus-Forge 和 Atropos 的职责边界与交接契约 |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | 系统边界、运行时序、模块职责和依赖方向 |
| [`ARCHITECTURE_CONSTRAINTS.md`](ARCHITECTURE_CONSTRAINTS.md) | 正确性、可复现性和边界约束 |
| [`DESIGN_DECISIONS.md`](DESIGN_DECISIONS.md) | 已接受的设计决策及兼容性影响 |
| [`CONFIGURATION.md`](CONFIGURATION.md) | JSON 配置、路径、时间语义和校验 |
| [`USER_GUIDE.md`](USER_GUIDE.md) | 因子研究的安装、数据准备、运行步骤、结果解释和常见问题 |
| [`DEVELOPMENT.md`](DEVELOPMENT.md) | 目录职责、命名、编码、环境、测试和扩展规范 |
| [`RECALL_PIPELINE.md`](RECALL_PIPELINE.md) | 三阶段研究产物、指标解释、正式/探索因子状态和发布流程 |
| [`RECALL_EVALUATION.md`](RECALL_EVALUATION.md) | 召回策略效果考核，含单路命中、自然扩容、固定预算增量召回率和评审模板 |
| [`recall/README.md`](recall/README.md) | 召回策略索引，链接到效果汇总、评价口径、共性经验和各策略计算说明 |
| [召回策略需求池](recall/README.md#召回策略需求池) | 按期查阅研究假设、输入依赖、PIT 风险和研究状态 |
| [多路召回融合层详细设计](recall_fusion/README.md) | F51 发布配置、历史融合回放、每日候选与 v2 人工核查 |
| [融合工程验收](recall_fusion/IMPLEMENTATION.md) | 开发顺序、文件契约、异常恢复和验收样例 |
| [融合诊断与实验](recall_fusion/EXPERIMENTS.md) | 八项诊断、F00–F11、容量曲线、同预算比较及前向验证 |
| [排序模型索引](ranker/README.md) | [一期需求](ranker/DEMAND_P1.md)、样本与特征、训练导出、Engine 推理、Top N 排序评价和回测 |
| [排序回测指标](ranker/EVALUATION.md) | [字段契约](ranker/REPORT_SCHEMA.md)、[页面规范](ranker/REPORT_DESIGN.md)、[排序报告技能](https://github.com/52Pig/AweKit/blob/0ba0bfe0246febba9a641802b0c4a4d741e55947/skills/quant/ranker-backtest-report/SKILL.md) |
| [`CHANGELOG.md`](CHANGELOG.md) | 未发布和历史变更记录 |

项目根目录的 [`README.md`](../README.md) 是面向使用者的概览和快速开始。
各目录下的 README 说明本地数据、生成结果和脚本分类。
