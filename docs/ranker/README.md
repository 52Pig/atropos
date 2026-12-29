# 排序模型

**候选输入状态。** 九路已有独立名单，九路排序池仍[待冻结验收](DELIVERY.md#九路基线与排序池)。按[融合层接入计划](../recall_fusion/IMPLEMENTATION.md)，排序将绑定指定池清单，在池内产生 Top20，保留历史池的读取方式。全并集实验需先验证模型容量、填充掩码与推理开销，不直接替换现行 500 只预算。

quant_etl 按 T 日在市 A 股逐日交付全市场特征、样本索引和监督，训练主表独立于召回。Hep 先用全市场预训练，再用 Atropos 冻结的历史召回池做专项微调对照。最终验证、测试和回测共用同日同池，最多 500 只选 20 只。[交付与验收](DELIVERY.md#全市场训练与每日推理)。

[排序输出目录与复跑规则](INFERENCE.md#排序输出目录) · [交付目录速查](DELIVERY.md) · [冻结池及特征](DATA.md) · [训练发布](TRAINING.md) · [本地回测报告](REPORT_SCHEMA.md)。三个仓库的 `output/` 均在 Git 之外。

[quant_etl 数据需求](ETL_P1.md) · [上游 Issue #11](https://github.com/52Pig/quant_etl/issues/11)

排序模型接收每日已合并、去重和截断的股票池，对池内每只股票打分，按分数选出 Top N，交给回测或仓位模块。第一期要回答的问题是，同一天给定同一批股票，训练好的模型能否比现有等权打分选出更多标准目标股，并在扣费后改善账户表现？

**一期可开始接口开发，完整训练暂缓。** 见[开发前实测](PREFLIGHT.md)。 下列文件描述拟建的接口与验收标准。当前已有阶段二等权排序器，尚未据此发布训练模型。

| 阅读顺序 | 文档 | 主要使用方 |
|---|---|---|
| 1 | [排序模型需求清单（第一期）](DEMAND_P1.md) | 三项目共同确认问题、范围与交付 |
| 1a | [一期模型架构与论文依据](MODEL_P1.md) | 首选方案、监督目标、同池消融与选型 |
| 2 | [样本与特征契约](DATA.md) | quant_etl 产出训练样本和同口径推理特征 |
| 3 | [训练与模型交付](TRAINING.md) | Hephaestus-Forge 训练、验证、导出 |
| 4 | [推理与回测](INFERENCE.md) | Atropos 加载 Engine，逐日打分和交易回放 |
| 5 | [排序评价与报告](EVALUATION.md) | 研究、评审和发布决策 |

## 后续需求

[一期两阶段训练与验收](TRAINING.md#一期两阶段验收) · [二期需求变更记录](DEMAND_P2.md)

## 本地磁盘与保留范围

见[三项目输出与磁盘预算](DELIVERY.md#磁盘预算与保留范围)。

## 研究与审计

排序研究使用 AweKit 的 `atropos-ranker-research` v1.6.0，按[训练与验证要求](TRAINING.md)逐折检查未来函数和过拟合。报告环节调用 `ranker-backtest-report`。

## 排序回测报告

[指标与公式](EVALUATION.md) · [字段契约](REPORT_SCHEMA.md) · [页面规范](REPORT_DESIGN.md) · `ranker-backtest-report` (AweKit skill v1.3.0)

以上规范覆盖后续所有排序模型。独立报告生成器待开发，现有阶段二概览继续保留。

三方按[项目边界](../PROJECT_BOUNDARIES.md)交接。现有[三阶段流水线](../RECALL_PIPELINE.md)提供运行和文件约定。本目录独立维护排序需求、模型版本和评价口径。召回需求编号、通路发布状态与召回准入指标均不随排序实验改变。
