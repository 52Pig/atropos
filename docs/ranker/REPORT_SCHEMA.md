# 排序模型回测报告字段契约

版本 ranker_backtest.v1，阶段 rank。适用于所有排序模型版本。计算以[排序评价标准](EVALUATION.md)为准。此处定义拟实现的独立报告接口，现有阶段二概览页不能证明已满足本契约。

## 文件与身份

[排序一期独立运行](INFERENCE.md#排序输出目录)以 Atropos 的 `output/rank_pipeline/{model_id}/runs/{run_id}/` 为根。下文所有 `rank/` 路径均相对该根目录。审阅已有联合流水线时按原运行清单定位，不移动历史报告。

rank/report.html 只写轻量链接，不内嵌报告副本，从入口页按相对链接 `../evaluations/{report_id}/ranker_report.html` 打开独立报告。每个报告目录仅保存一套 ranker_report.html、ranker_report.json、metrics.csv、daily.csv、equity.csv 和 audit.json。原始逐股分数、订单和成交以相对路径及哈希引用。评价目录只读冻结的 rank/predictions/，写入后不得污染预测目录。禁止读写 recall_report.* 作为排序结果。

- JSON 顶层必含 schema_version、stage、report_id、run_id、status、model、baseline、inputs、period、top_n、target_k、metrics、annual、rolling、account、audit、artifacts。报告身份绑定模型版本、配置、池和预测指纹、时间折、标签版本、成本、代码与评价器版本。
- [一期两阶段实验](TRAINING.md#一期两阶段验收)另填 audit.training_comparison。market 记录全市场预训练与简单模型的逐折命中差、区间、各期 LogLoss、PR-AUC 和校准误差。pool 记录同池冻结预训练、仅池内从头训练、预训练后微调、等步数全市场续训与等权基线的日均命中、微调相对各组的配对差及多重校正区间。每组绑定运行、父权重、训练范围、池指纹（适用时）、时间折、更新步数和证据路径。分开填写预训练、专项和账户结论。缺少必要对照记 partial，同池比较的成员不一致记 invalid。其他排序实验可记 NA 并说明原因。
- 验收反例：若微调比冻结模型多命中 0.2 只/日，却比等步数续训少 0.1 只/日，不能认定专项优势。全市场模型用于新增召回时单独走召回报告。
- model 和 baseline 分别给出标识及版本、模型或规则指纹、特征版本、模拟生效时间、实际发布时间、训练截止和用途。规则模型无训练字段时标记不适用。inputs 绑定信号截止、交易日历、每日池、v2、基准、行情和费用版本。
- status 取 complete、partial、invalid。无账户回测或缺必要证据时为 partial，时间泄漏、基线池不一致、预测被改写或身份无法核验为 invalid。两种状态均禁止给出通过结论。complete 仅表示材料完整。
- metrics.csv 采用长表，字段为 report_id、series、scope、period、metric、value、unit、aggregation、numerator、denominator、valid_days、missing_days、ci_low、ci_high、na_reason。series 区分模型、等权基线、同池随机期望、沪深 300 和配对差值。仅对适用的系列计算指标。
- 比率以小数存储，页面百分比乘 100，两个比率相减以百分点展示。计数用只或日，金额注明币种。空值用 JSON null 或 CSV 空字段并记录原因。日均比例保留逐日分母，禁止由全期总数反推。

## 逐日事实与必报指标

daily.csv 每个模型、每个信号日一行。字段分为以下几组。预测时点字段和事后评价字段只在离线评价目录对齐。

| 组 | 必填字段 |
|---|---|
| 日期与名单 | signal_date、series、fold、pool_hash、pool_count、scored_count、selected_count、top_n、target_k、label_status |
| 判定与上限 | valid_pool_count、valid_selected_count、market_target_count、pool_target_count、top_hits、attainable_hits、pool_pass_count、selected_pass_count、unknown_count |
| 概率与排序 | top_precision、slot_hit_rate、fill_rate、market_coverage、pool_capture、attainable_capture、pass_precision、pass_lift、expected_hits、ndcg、ic、rank_ic |
| 收益与稳定性 | pool_return_5d、selected_return_5d、selected_pass_return_5d、有效收益数、分层收益、边界分差、选中集合重合率及 NA 原因 |

market_target_count 为全市场 G，pool_target_count 为池内 Q，top_hits 为 H。pass 表示 v2 达标布尔值，target 表示标准全市场 Top K。汇总必须含[评价标准](EVALUATION.md)全部适用项，包括 ICIR、RankICIR、日等权与微平均、年度、滚动、留出区间、同池配对差及区间。分层与可变长度明细可通过独立表关联。

equity.csv 每个交易日和账户一行，包含 trade_date、series、nav、daily_return、drawdown、cash_weight、turnover、order_count、fill_count、rejected_count、fees、tax、slippage_cost。基准无需填模拟订单。账户汇总给出累计和年化收益、年化波动、最大回撤与恢复、Sharpe、Calmar、主动收益、跟踪误差、信息比率、成交率、容量和成本压力测试。按交易日对齐净值，不强行和信号日逐行配对。

## 特征与任务审计

按模型版本记录全库版本、实际读取列清单哈希、截面宇宙、中性化方式、行业与规模暴露、已启用特征组、缺失原因与覆盖率、各任务门控分布、共享层梯度冲突诊断、逐组消融的同池命中差及区间。未执行项单列，缺失标志对照单独报告。

## 多期限分类字段

三任务模型的预测文件保留 p_1d、p_5d、p_10d 和独立 score。manifest 记录列序、标签定义版本、实验组、排序分数来源与榜单监督成熟时刻审计。主比较报告 top_hits 的日均值和 slot_hit_rate 及其同池配对差。研究对照无对应输出时记 NA。分类指标按 horizon_days 分列，同时记录计时基准、买入日和退出日相对信号日的交易日偏移，逐期保存成熟范围、有效分母、正例数和概率评价。等权对照没有概率时标记不适用。标准五日指标保持原义。

## 训练资源证据

训练模型的报告引用 Hep 的 resource_profile.json 与监控日志哈希，展示进程树内存与显存峰值、缓存预算、预取批次、梯度累积天数、超限事件及压测结论。缺证据记未验证，等权规则模型记不适用。

## 时点和过拟合审计

audit.json 的 temporal_audit 按折记录训练与验证标签最晚可用时刻、训练截止、预处理拟合范围、模型锁定与生效时刻、首个测试决策、未来分区扰动、无标签推理和越界拒绝测试。selection_audit 记录搜索预算、实际试验数、最佳步、测试集首次访问和重用情况。检查项同时保存状态、证据路径、失败日期与原因。缺证据记 partial，时点泄漏或测试选型使对应独立验证无效。

## 验收样例

1. 池内 500 只均可判定，标准目标 20 只，池内 6 只，选 20 只中 3 只。命中率 15%，池内捕获率 50%，同池随机期望 0.24 只。若 N 改为 10、命中仍为 3，命中率变为 30%，全市场覆盖率仍为 15%。
2. Q 为零而选中股均可判定时，标准命中率为零，池内捕获率为空。只有 8 只入池、选满 8 只、命中 2 只且均可判定时，可判定命中率 25%，按 20 个名额算为 10%。
3. 选 20 只，2 只标签未知，命中 3 只。可判定命中率为 3/18，名额命中率为 3/20，原名单必须保持 20 只。空池、常数分数和账户缺失分别给出原因。
4. 断言 H ≤ min(Q, 可判定入选数)，Q ≤ min(全市场目标数, 可判定池数)，选中数 ≤ min(N, 池数)。以逐日事实复算日均和微平均，以账户净值重算最大回撤。核对 HTML、JSON、CSV 只存在展示舍入差异。
