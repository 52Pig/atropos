# 多路召回融合层

[pipeline.py](pipeline.py) 从已发布的独立通路目录按日读取，生成 F00–F03、F07、F12–F36 历史研究池。F10 动态容量通过冻结的轮询名单单独评价。入口使用现有 [CLI](../backtest/recall_pipeline/cli.py)，评价使用独立的 [fusion_report.py](../backtest/recall_pipeline/fusion_report.py)。安装项目 rank 可选依赖后按[操作说明](../../docs/recall_fusion/README.md)执行。保持现有生产流水线不变。
