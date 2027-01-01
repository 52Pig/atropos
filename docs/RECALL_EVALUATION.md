# 召回策略效果考核与评估明细

标准 v1.7，适用范围为 Atropos 多路多头召回。采用评价标签 v2，历史 v1 单列。运行方法见[因子研究流程](RECALL_PIPELINE.md)。

**目标是在每日去重候选总预算 B 内，最大化以次日最高价为基准、到第 5 个交易日收盘复权收益严格大于 3% 且通过进出限制的股票覆盖率。** 比较通道组合看按交易日等权的 Recall@B，有空位时看新增命中与独有候选精度，双方满额时看替换后的净增命中与 ΔRecall@B。

本阶段仅使用 `recall_target`。报告中的 `rank_target`、Top20 覆盖率、排序表现和组合回测均不参与召回评级。候选超额收益、独立年化收益与 IC 仅供诊断。

## 1.1 统一产物与表头

每次探索、复核和发布申请都必须使用同一组 UTF-8 CSV 产物。表头顺序固定，缺失字段、额外字段、字段改名或列顺序变化都视为 schema 不兼容，必须提升 `schema_version` 并新建评估运行。日期使用 `YYYY-MM-DD`，证券使用 PIT `security_id` 或运行清单声明的规范代码，比例和收益保存为小数而不是百分数。空值写空字段并在 manifest 记录原因，不以零代替 NA。

最低必交文件及固定表头如下。

`natural_increment_daily.csv` 用于自然扩容和等数量随机对照。

```text
comparison,scope,signal_date,valid_targets,baseline_routes,added_routes,baseline_evaluable,augmented_evaluable,baseline_precision,augmented_precision,baseline_candidate_count,baseline_hits,baseline_recall,augmented_candidate_count,augmented_hits,augmented_recall,unique_candidates_added,unique_target_hits_added,incremental_recall,unique_evaluable,random_sample_count,random_pool_count,random_pool_target_count,random_expected_hits,random_expected_recall_increment,random_excess_hits,random_excess_recall,unique_precision,unique_lift,repeated_hits
```

`fixed_budget_daily.csv` 用于每个登记预算的真实截断和新进挤出。

```text
comparison,scope,budget,signal_date,valid_targets,baseline_routes,added_routes,baseline_evaluable,augmented_evaluable,baseline_precision,augmented_precision,baseline_candidate_count,baseline_hits,baseline_recall,augmented_candidate_count,augmented_hits,augmented_recall,new_hits,displaced_hits,truncated_count,crossed_cap,net_target_hits,delta_recall,baseline_fill_rate,augmented_fill_rate
```

`annual_stability.csv` 用于年度稳定性。

```text
comparison,scope,budget,year,valid_days,all_paired_days,baseline_recall_mean,augmented_recall_mean,delta_recall_mean,all_paired_delta_recall_mean,positive_delta_day_fraction,mean_net_target_hits,mean_random_sample_count,mean_random_expected_hits,mean_random_hit_advantage,mean_random_expected_recall_increment,mean_random_recall_advantage,random_hit_advantage_positive_day_fraction,random_recall_advantage_positive_day_fraction
```

`rolling_stability.csv` 用于固定长度滚动窗口。

```text
comparison,scope,budget,window_length_days,window_start,window_end,valid_days,mean_delta_recall,positive_delta_day_fraction,mean_random_recall_advantage,fully_filled_days
```

`event_cluster_stability.csv` 仅在策略登记了事件簇时提交。

```text
comparison,scope,cluster_id,cluster_start,cluster_end,cluster_signal_days,cluster_unique_target_hits,full_mean_incremental_recall,leave_cluster_out_mean_incremental_recall,incremental_recall_change,leave_cluster_out_random_recall_advantage
```

`b500_daily_metrics.csv` 用于各组合在实际去重预算上限下的逐日质量。

```text
combination,date,candidates,hits,targets,precision,recall,f1,mean_return_5d,hit_mean_return_5d,hit_return_observations
```

`summary.csv` 的固定表头如下。

```text
comparison,scope,budget,observations,all_paired_observations,underfilled_paired_days,mean,lower_95,upper_95,all_paired_mean,all_paired_lower_95,all_paired_upper_95,mean_baseline_precision,mean_augmented_precision,mean_baseline_recall,mean_augmented_recall,mean_unique_precision,mean_unique_lift,mean_repeated_hits,mean_new_hits,mean_displaced_hits,crossed_cap_days,mean_truncated_count,unique_evaluable_days,micro_unique_precision,mean_unique_candidates_added,mean_unique_target_hits_added,mean_random_sample_count,mean_random_expected_hits,mean_random_expected_recall_increment,random_control_observations,mean_random_hit_advantage,random_hit_advantage_lower_95,random_hit_advantage_upper_95,random_hit_advantage_positive_day_fraction,random_hit_advantage_zero_day_fraction,random_hit_advantage_negative_day_fraction,mean_random_recall_advantage,random_recall_advantage_lower_95,random_recall_advantage_upper_95,random_recall_advantage_positive_day_fraction,random_recall_advantage_zero_day_fraction,random_recall_advantage_negative_day_fraction,positive_day_fraction,zero_day_fraction,negative_day_fraction,mean_net_target_hits,mean_baseline_fill_rate,mean_augmented_fill_rate
```

`summary.csv` 为逐日表的汇总结果，字段与 `b500_daily_metrics.csv` 的 `combination` 维度相同，汇总 JSON 必须同时保留日均和微平均字段。`route_review.csv` 是跨表复核摘要，固定表头如下。

```text
standard_version,run_id,evaluation_id,dataset_version,baseline_routes,added_route,budget,mature_days,baseline_candidates,augmented_candidates,baseline_precision,augmented_precision,baseline_recall,augmented_recall,baseline_f1,augmented_f1,baseline_return_5d,augmented_return_5d,unique_evaluable,unique_precision,unique_lift,added_hits,random_expected_hits,random_excess_hits,hit_lower_95,hit_upper_95,incremental_recall,random_excess_recall,recall_lower_95,recall_upper_95,full_days,net_hits,delta_recall,delta_lower_95,delta_upper_95,rolling_windows,rolling_positive,rolling_min_random_excess_recall,cluster_count,min_leave_cluster_out_random_excess_recall
```

每个评估目录还必须包含 `manifest.json`，至少记录 `schema_version`、运行和评估 ID、标签版本、正式基线路线、待测路线、候选上限、预算、区块长度、Bootstrap 次数和种子、候选及标签指纹、代码指纹、有效日期数与故障日期。正式基线必须来自当前配置中所有 `published` 因子，不能由单次运行临时指定。若要评估不同基线，必须新建 manifest 和评估目录。

## 1. 固定考核项

| 评估对象 | 必报指标 | 要回答的问题 |
|---|---|---|
| 单路 | Precision@K、Recall@K、Lift@K、实际候选数 | 同样名额下能找到多少达标股，效率是否高于随机抽样 |
| 自然扩容（主口径 B≤800） | 去重规模、Precision、Recall、F1、日均新增命中、独有候选 Precision 和 Lift、增量召回率、并集 Precision 和 Recall、未来 5 日平均收益、累计收益、最大回撤、**新增**命中 `recall_target=true` 候选的未来 5 日平均收益及观测数、等数量随机扩容的命中/Recall/F1 期望及策略优势、配对区块置信区间 | 在最多 800 只的实际并集下，新增股票是否提高覆盖且保持候选质量，F1 增益是否超过单纯扩容 |
| 固定预算 | 两组 Recall@B、ΔRecall@B、新增与挤出命中数、净增命中数、填充率 | 名额受限时，引入该路能否提高覆盖 |
| 稳定性 | 分年及滚动结果、正增量日占比、最差窗口、有效样本数 | 贡献是否持续，近期是否衰减 |

相同日期、股票池和候选数下，Precision、Recall 和 Lift 由同一命中数决定，不重复加权。单路 Lift 高的通道可能与现有池高度重合，仍需做增量实验。

在保留既有未来五日收益、累计收益、回撤及其定义的基础上，新增 `hit_mean_return_5d`，只对候选中 `recall_target=true` 的命中股票求平均，并同时报告收益观测数。目标命中集合按标签定义均应超过 3%，该新增指标描述命中股票的收益幅度，不替代或重定义已有收益、命中数、Recall 或增量指标。

## 2. 先固定评估条件

评审前登记基线通道、待测通道、名额和合并规则。查看结果后更换口径应另开实验。

| 参数 | 默认口径 |
|---|---|
| 评估频率 | 按交易日生成信号，按信号日归属年份。非每日策略预先固定调仓日历 |
| 单路预算 K | 100，对应示例配置的 `candidate_per_factor`。另报 K=20、50 的敏感性 |
| 总预算 B | 默认 800，对应 `max_merged_candidates`。增量评估默认另报 100、200、300、500 只的敏感性。变更上限时显式指定 `--budgets` 包含实际 B，并重新登记对照 |
| 主预测期 H | 固定为 5 个交易日，另报 1、10、20 日诊断结果，禁止事后挑选最佳期限 |
| 滚动稳定性 | 252 个连续成熟信号日，步长 1 日；报告每窗平均增量、正增量日比例、有效日数和最差窗口。固定预算另列窗口内双方满额天数，并保留全部配对日敏感性 |
| 达标股标签 | 按第 2.2 节计算的压力情景毛收益严格大于 3%，其他阈值只能作为预先登记的敏感性实验 |
| 基准 | 单路使用当日等概率抽样期望。自然扩容随机对照固定基线池，再从基线未覆盖的有效评价股票中抽取同等数量。固定预算比较按登记的基线名单和合并规则计算 |
| 样本划分 | 按时间划分开发、验证和最终样本外区间。记录所有试过的通道和参数 |

每路最多 100 只。本节 B=800 用于融合前的多路去重合并评价。融合后最多 500 只送入评分，默认选出最多 100 只（`top_n`）。融合效果按 B=500 单独评价。严禁用当天未来达标数量、未来可交易性或标签是否有效调整入池名单。

### 2.1 股票池与候选

1. 信号日 t，用当时可得的上市状态、上市天数、风险标记和交易条件确定共同股票池 U。记录每项过滤前后的数量。保留历史退市股票，禁止用今天的成分股回填历史。
2. 在 U 内按通道原始排名取前 K 个不同证券，只计 `side=long`。沿用已保存的 rank，重建时固定同分规则。按日期和统一证券标识去重，保留所有来源。低分组另做方向诊断。
3. 因子缺字段、预热不足或得分缺失会减少可选数。报告有分数股票数占 U 的比例、实际返回数及名额填充率（返回数 / K）。各路共用评价分母，不能按各自有分数的股票重定义达标股。
4. 跨运行合并时核对交易日历、股票标识、行情与复权指纹、数据可用时点、过滤和标签规则。无法对齐时分开报告。仅有各路股票池数量无法还原共同股票池成员。

### 2.2 标签与时间边界

T 日收盘后生成信号。v2 主标签用 `R(t,5) = [Close(T+5) × F(T+5)] / [High(T+1) × F(T+1)] − 1`。F 为对应交易日的后复权因子，原始价格先还原到分。入场日算第一天，等于 3% 不达标。取次日最高价衡量日内最不利买价下的收益，只有收盘后才知道该价格。模型无法按这个价格预先下单，也不能用它生成信号。v1 和阶段一 IC 的收盘到收盘口径保留用于历史对照。不同标签版本的指标不能直接拼接。

| 情况 | v2 处理 |
|---|---|
| T 日收盘涨停或次日盘中触板 | 不单凭这项排除。次日开盘正常时仍以日内最高价计算 |
| T+1 开盘涨停，T+5 收盘跌停，或任一端明确零量 | 有效负样本，计入分母。标记原因，收益留空，避免把不可成交价格当作已实现收益 |
| 缺行情、无法确定限价、价格越界等且无已知阻断 | `unknown`，不判输赢，单报缺失，原候选名额不回填 |
| 未到 T+5 | `not_matured`，不参与评价 |
| 两端通过检查 | 按压力情景毛收益计算 `recall_target`。从达标集合按收益降序选出配置数量作为下游标签，同收益按信号日代码升序 |

次日开盘收益 `open_return_5d` 和费用情景 `net_return_5d` 只供诊断。费用按两端各 1,000 股的费率估计，采用默认佣金、最低收费、卖出印花税、过户费和每边 1 个基点滑点。未模拟历史费率变化、排队成交或冲击成本。前 20 个交易日含信号日的成交额均值及进出日全天成交量仅作容量参考。退出受阻后最多观察 20 个交易日，遇到未知即停止，首次可卖收盘价只用于延迟退出诊断。

未来收益只参与离线评价。信号日收盘后提交的订单最早在后续交易日成交。次日涨停、停牌和未成交必须保留在执行统计中，不能据此回删信号日候选。多日标签相互重叠，禁止将每日标签均值复利成年化收益。

### 2.3 缺失与异常

- 评价池 E 是 U 中有有效未来 5 日标签的股票。达标集合 G 是 E 中通过进出检查且满足 `R(t,5) > 3%` 的股票。达标标签表示超过预设收益阈值，不代表实际交易一定能按该价格成交。
- 先锁定候选再与 E 取交集，得到可评价候选 C。缺失标签不补位、不填零。分别报告全池和候选标签覆盖率、停牌及退市缺失数。覆盖差异明显时补做缺失敏感性分析，说明偏差方向和结论是否改变。
- 区间尾部未满 H 日的信号标记为未到期。E 为空或低于预设最小横截面时不计命中指标，列明原因。有效日内正常返回空集时，Recall 计 0，Precision 和 Lift 记 NA。文件缺失或任务失败单列故障，不能当作正常空集。
- 所有比率分母为零时记 NA。汇总同时列出计划日、有效日、空召回日、故障日、未到期日和各指标有效观测数。对照实验使用相同可评价日期，并披露排除比例。

## 3. 每日命中质量

记 M 为 E 的股票数，P 为 G 的股票数，k 为 C 的实际股票数，h 为 C 与 G 的交集大小。按日先算指标，再对有效日等权平均。若另报全期累计命中数除以累计分母，标为微平均。

| 指标 | 每日公式 | 解释 |
|---|---|---|
| Recall@K | h / P | 全部达标股中找到了多少 |
| Precision@K | h / k | 可评价候选中达标股占比 |
| 随机命中期望 | k × P / M | 同样名额随机抽取的期望命中数 |
| Lift@K | (h / k) / (P / M) | 1 倍对应随机期望，使用当日真实达标比例 |
| 超额命中数 | h − k × P / M | 相比随机平均多找到几只 |
| 候选平均超额收益 | C 与 E 中各自有可计算收益的样本等权均值之差 | 衡量命中之外的收益幅度，同时报告候选收益中位数 |

### 3.1 B=800 多路自然扩容强制指标

多路召回以去重后的实际名单为评价对象，最多保留 800 只。每日必须同时报告：

| 指标 | 计算方式 |
|---|---|
| 并集 Precision | 并集命中数 / 并集可评价候选数 |
| 并集 Recall | 并集命中数 / 当日达标股票数 |
| 并集 F1 | `2 × Precision × Recall / (Precision + Recall)`，分母为零记 NA |
| 候选未来 5 日收益 | 并集可评价股票的 `forward_return_5d` 等权平均，同时报告中位数 |
| 累计收益 | 将每日候选未来 5 日平均收益按信号日顺序形成等权净值，报告 `净值终值 - 1` |
| 最大回撤 | 基于上述等权净值曲线计算历史峰值到后续谷值的最大跌幅 |

汇总表同时报告日均值和微平均值。累计收益与最大回撤只用于候选质量诊断，不把重叠的 5 日标签解释为可直接交易的年化收益，也不替代固定预算准入检验。自然扩容发生截断时，所有指标必须基于实际送入下游的最多 800 只名单计算，并单列截断日期和截断数量。

标准实现使用 `backtest.recall_pipeline.multi_route_metrics` 生成逐日明细和汇总 JSON。该命令只读取已经冻结的 Stage 1 holdings 与 `recall_rank_targets/v2` 标签，不重新计算因子。输出中的累计收益和最大回撤基于每日候选未来 5 日平均收益形成的等权诊断曲线，因 5 日标签相互重叠，不能解释为可交易账户净值。

并集以去重后的实际规模计算，标记为 Recall@并集、Precision@并集和 Lift@并集。单路召回率上限为 `min(k,P) / P`。候选预算不同时，同时看 Lift 和固定预算实验。

**算例**　当 M=5,000、P=500、k=100、h=20 时，Recall 为 4%，Precision 为 20%，随机期望命中 10 只，Lift 为 2 倍，超额命中 10 只。即使 100 只全部命中，Recall 上限也只有 20%。

## 4. 增量召回率（Incremental Recall）

### 4.1 自然扩容，衡量互补性

固定同一交易日、同一评价池 E 和达标集合 G。记 S 为基线各路可评价候选的去重并集，C 为待测通道候选，D 为 C 中未被 S 召回的股票。评估新增通道时 S 取当前召回池，复核已有通道时 S 取其余全部通道。报告基线成员，逐路加入的结果依赖加入顺序。

| 指标 | 每日计算 |
|---|---|
| 两路候选重合度 | 两路候选交集数 / 并集数 |
| 两路达标命中重合度 | 两路各自命中集合的交集数 / 命中集合的并集数 |
| 重复命中数 | C 和 S 共同命中的达标股数，每股只计一次 |
| 新增命中数 d | C 的命中数 − 重复命中数，等于 D 中的达标股数 |
| 增量召回率 | Recall(S ∪ C) − Recall(S) = d / P |
| 独有候选 Precision | d / 可评价独有候选数，分母为零记 NA，另报有独有候选的天数 |
| 去重并集 Precision、Recall | 并集命中数分别除以可评价并集数和 P。并列报告原池与新池 |
| 独有候选 Lift | (d / D 的股票数) / (P / M) |

自然扩容的增量必定非负。共享命中无法归给某条独有通道，逐路移除的增量不能相加还原并集召回率。另报过滤标签前的实际新增候选数，便于估计额外名额。

每天记录实际增加几只、额外命中几只、这些新股票的命中率，以及合并前后的整体精度和覆盖率。日均新增命中包含零新增的成熟日，按交易日等权汇总独有精度，另报累计新增命中除以累计可评价独有候选数。若未截断并集超过 B，必须另算截断后真正送入评分模型的结果。

对预先定义了事件簇的策略，按事件簇报告独有候选和命中贡献，并逐簇剔除后重算平均增量 Recall。该项只做集中度稳健性诊断，不得据此删除某类行情、挑选参数或改变准入门槛。

#### 等数量随机扩容对照

自然扩容的 Recall 通常不会低于原池，但这本身不能证明新增通道会挑中更好的股票。因此，对每个“基线池 + 待测通道”比较，必须增加同名额随机扩容基准。候选和 manifest 冻结后，才读取共享评价标签并计算：

记 U 为当日有有效标签的股票集合，G 为其中达标集合，S 为基线候选，D 为待测通道中未被 S 覆盖且有有效标签的独有候选。设 n=|D|，随机对照池为 U\S，剩余股票数 Mᵣ=|U\S|，剩余达标股数 Pᵣ=|G\S|，当日全体达标数为 P=|G|。

| 指标 | 公式 | 含义 |
|---|---|---|
| 等名额随机命中期望 | E[Hᵣ] = n × Pᵣ / Mᵣ | 保留基线池后，从剩余有效评价池等概率抽取 n 只时的期望命中数 |
| 策略命中优势 | H_D − E[Hᵣ] | 策略独有候选比等名额随机扩容多或少找到的达标股数 |
| 等名额随机 Recall 增量期望 | E[Hᵣ] / P | 随机新增命中折算到当日全体达标股的覆盖增量 |
| 有效 Recall 增量 | H_D / P − E[Hᵣ] / P | 策略增量 Recall 扣除仅由增加 n 个名额带来的随机期望 |

`Mᵣ=0` 时随机样本不可定义，记 NA；`P=0` 的日期不进入 Recall 比较，并按既有规则单独记录。随机基准是有限总体无放回抽样的精确数学期望，不生成一份随机候选名单，不模拟成交或可部署的随机策略。它只使用评价标签进行离线基准，绝不能参与候选生成、排序或补位。

当 B=800 截断导致实验池挤出基线候选时，随机 F1 必须采用同一实际容量口径。令 `S'` 为实验池中保留下来的基线候选，`A` 为实验池中实际新增且标签有效的候选，`n=|A|`。随机对照保留 `S'`，并从 `U\S` 中等概率无放回抽取 n 只，替换实际新增名额。其期望命中为 `|S'∩G| + E[Hᵣ]`，候选数为 `|S'∩U| + n`，随机 F1 为 `2×期望命中/(候选数+P)`。这使实际池和随机池有相同的有效候选数，并扣除实际被挤出的基线命中。不得用未截断的“基线候选数 + 新增数”与已截断的实际 F1 比较。

每日列出 n、实际新增命中、随机命中期望、命中优势、实际 Recall 增量、随机 Recall 增量期望和有效 Recall 增量。对每日“实际值减随机期望”作配对区块 bootstrap，默认连续 20 个交易日、2,000 次、固定随机种子，同时列 95% 区间、有效日数和正/零/负差日比例。逐年列同样的均值和正差日比例。随机优势区间跨零时不能声称策略优于等名额随机扩容；区间上限低于零表示当前样本下劣于随机扩容基准。

### 4.2 固定预算，衡量名额替换后的净贡献

1. 对照组使用基线通道，实验组加入待测通道。两组使用相同日期、各路 K、总预算 B 和合并规则。已有通道的相对顺序不变，记录新增通道位置。
2. 默认按名次从小到大，每轮按通道名称升序查看同一名次的 long 候选。重复项跳过且本轮不补取，耗尽的通道跳过。入选证券保留全部来源及分数。达到 B 只或所有列表耗尽即停止。若生产已有配额规则，两组统一沿用并记录。
3. 先锁定两组名单，再关联标签。记两组可评价集合为 C₀ 和 C₁。新增命中 g 为 C₁ 独有的达标股数，挤出命中 l 为 C₀ 独有的达标股数。共享命中抵消。
4. 每日 **ΔRecall@B = Recall(C₁) − Recall(C₀) = (g − l) / P**。结果乘 100 后以百分点报告，同时列出两组原值和净增命中数。正值代表同预算覆盖提升，负值代表损失。不可用自然扩容的 d 代替净增命中数。
5. 填充率按标签过滤前去重名单数除以 B 计算。主表按双方均填满 B 的有效日等权汇总，另报全部配对有效日结果、两组填充率、标签覆盖率和未满天数。若没有共同填满日，同名额结论记 NA。P=0 时 Recall、增量召回率和 Lift 均记 NA，单列天数。不得将缺失标签对应的名额重新分配。

### 4.3 800 只上限下的判定

| 当日情况 | 必须回答的问题 |
|---|---|
| 合并后仍有空位 | 原池全保留。每新增一批股票能多找对几只，独有精度及 Lift 如何，整体 Precision 和 Recall 怎么变 |
| 加入新路后首次超过上限 | 按实际名单报告新增、挤出、净增命中及截断数。单列跨越上限的日期，避免把扩容收益算成等额替换收益 |
| 两组均达到 800 只 | 报告 ΔRecall@800、净增命中、两组 Precision@800、Recall@800、配对区间及年度方向 |
| 双方共同满额日为零 | 同名额替换结论记 NA，仍报告自然扩容和全部配对日结果，不能用 100 只预算的负增量直接否决扩容 |

例如原池 420 只，新路去重后增加 100 只，评分模型最多接收 500 只。若实际新进 90 只、原池被挤出 10 只，新进命中 16 只、挤出命中 3 只，则评分池净增 13 次命中。

**算例**　当日有 500 只达标股，基线召回 300 只、命中 65 只。新通道命中 28 只，其中 5 只已被基线命中。自然扩容新增 23 只达标股，Recall 从 13% 升至 17.6%，增加 4.6 个百分点。

若 B=300，重新合并后新进入名单的股票中有 12 只达标，被挤出的股票中有 9 只达标。实验组命中 68 只，Recall 为 13.6%，**固定预算净增 3 只，增加 0.6 个百分点**。若挤出 14 只达标股，结果则为 −0.4 个百分点。

## 5. 稳定性与评审规则

- 按日计算后等权平均，保留全期、自然年及每月末回看 252 个交易日的完整窗口。报告最差窗口、ΔRecall@B 为正、为零、为负的日占比，以及单路 Lift 大于 1 的日占比。按市场、行业、市值或流动性分层时披露样本量。
- 在开发期确定通道和预算，验证期比较方案，最终样本外区间独立复核。标签终点不得跨入下一评估区间。记录所有试过的配置。
- 5 日标签存在重叠。对配对日度 ΔRecall@B 的均值，以连续交易日分块自助法估计 95% 区间。默认块长 20 个交易日，重采样 2,000 次，记录随机种子。区间跨零时标为方向未确认，样本不足以形成多个块时仅报描述统计。
- 评审前登记最小有意义增量、有效日数和覆盖要求。未预设时报告实测值，保留待定结论。现有 IC 标记仅供诊断，输入不可用须单独说明。

| 证据 | 召回层建议 |
|---|---|
| 日期、输入、标签、基线或预算无法对齐 | 暂不判定，列明待补证据 |
| 自然扩容有新增命中，固定预算无改善 | 仅作扩容备选 |
| 固定预算增量为正，但置信区间跨零或近期持续衰减 | 保留观察，补充样本 |
| 样本外固定预算增量稳定为正，达到预设要求 | 建议纳入对应预算的召回池 |
| 多期固定预算净贡献为负 | 评估减少配额或移除，复核替代通道 |

## 6. 评审记录模板

| 记录项 | 应填写内容 |
|---|---|
| 实验身份 | 日期、run ID、标签版本、代码与数据指纹、通道及版本、评审人 |
| 对照设计 | 基线成员、待测通道、K、B、通道顺序、合并规则、样本分段和预设要求 |
| 数据质量 | 计划日、有效日、共同填满日、无达标股日、故障及缺失、标签覆盖率 |
| 单路与基线 | 实际候选数、命中数、Precision、Recall、Lift |
| 自然扩容 | 新增候选数、重复命中、日均新增命中、增量召回率、并集 Precision、Recall、F1、独有 Precision 和 Lift、候选未来 5 日收益、累计收益、最大回撤、随机期望命中及命中优势、随机期望 Recall 增量及有效 Recall 增量、随机扩容 F1 期望及 F1 额外贡献和配对区块区间、逐年稳定性 |
| 固定预算 | 两组填充率、Precision@B 和 Recall@B、跨上限天数、截断数、新增与挤出命中、净增命中、ΔRecall@B、全部配对日对照 |
| 稳定性与结论 | 分年结果、最差窗口、正增量日占比、置信区间、建议及复核条件 |

## 7. 现有产物与待补数据

路径相对于运行目录。下表区分现有证据与需要另行计算的指标，本文不改变程序和发布状态。

| 来源 | 用途与限制 |
|---|---|
| `recall/holdings/<因子名>/<日期>.csv` | 可重建候选、来源、重合及独有数。只含入选股票，不能确定全池优质股 |
| `recall/factor_universe_coverage.csv`、`recall/factor_metrics.json`、`recall/factor_daily_metrics.csv` | 核对覆盖、IC 和分组统计。因子相关矩阵不能替代候选集合重合度 |
| `output/evaluation_datasets/recall_rank_targets/v2/` | 共享的每日标准标签，召回和排序评价共用；`labels/YYYYMM.csv` 保存按月分片的逐股标签，`daily_summary.csv` 保存每日覆盖统计，`manifest.json` 记录规则和输入指纹。标签只供离线评价 |
| 策略运行目录下的 `evaluations/<评价ID>/daily_metrics.csv` | 核对单路日度命中。汇总计数无法还原重复或挤出命中，需用逐日候选文件与标签按日期、证券关联，分别重建两组名单 |
| 各阶段 `manifest.json` | 核对可复现性、输入依赖和产物版本。额外评估结果归入 Git 忽略的 `output/`，不覆盖原始运行产物 |

阶段二默认消费 `published` 因子。探索性联合试验需显式选择相应的 `selection_factor_scope`。研究结论、正式发布和实盘审批分别记录，执行时遵守[架构约束](ARCHITECTURE_CONSTRAINTS.md)和[配置契约](CONFIGURATION.md)。
