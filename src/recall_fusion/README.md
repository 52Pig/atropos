# 多路召回融合层

**融合策略必须独立。** 每个策略仅一个 src/recall_fusion/recall_fusion_f编号_名称.py 文件。直接读取原始召回证据、当时可用特征与已成熟历史，禁止调用其他融合策略、读取其排序或入选标记，也禁止在同文件先生成旧策略名单再加分或替换。对完整输入计算得分后只截断一次。历史归档校验和冻结后对照与新策略隔离。

[pipeline.py](pipeline.py) 从已发布的独立通路目录按日读取，生成 F00–F03、F07、F12–F36 历史研究池。F10 动态容量通过冻结的轮询名单单独评价。入口使用现有 [CLI](../backtest/recall_pipeline/cli.py)，评价使用独立的 [fusion_report.py](../backtest/recall_pipeline/fusion_report.py)。安装项目 rank 可选依赖后按[操作说明](../../docs/recall_fusion/README.md)执行。保持现有生产流水线不变。

## 融合策略文件规范

每个融合策略只维护一个 `src/recall_fusion/recall_fusion_f编号_英文含义.py`。中文注释写明输入、时间边界、计算公式、缺失值和并列处理。禁止在 output 内创建 Python 脚本。公共读写与校验复用 pipeline.py，评价复用 fusion_report.py，测试复用 tests/recall_fusion。

- [F51 模型与趋势](recall_fusion_f51_model_trend.py) 为历史基线。完整排序由调用方截取前 500。
- [F334 单层评分](recall_fusion_f334_direct_score.py) 已发布，适用于 2021–2025 历史回放。F317 等嵌套方案仅保留历史记录。

旧流程的批量回放接口保持兼容。未保留独立模块的方法见[实验记录](../../docs/recall_fusion/EXPERIMENTS.md#十路融合历史复核)。
