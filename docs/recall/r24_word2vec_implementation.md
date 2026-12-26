# R-24 Word2Vec 召回实施方案

## 1. 目标和边界

本方案把 Hephaestus-Forge 已生成的股票 Word2Vec 文件直接作为 R-24 的关系表示，Atropos 负责读取向量、构造信号日 trigger、计算候选相似度、冻结候选文件并接入统一召回评估。

本阶段不重新训练 Word2Vec，不读取 checkpoint，不使用未来标签选择 trigger、阈值或候选数量。词向量文件是外部固定输入，文件哈希和发布信息必须写入运行 manifest。

当前向量目录：

```text
D:\tool\pycharm_workspace\Hephaestus-Forge\output\recall\word2vec
```

直接依赖的文件：

| 文件 | 用途 | 必检内容 |
|---|---|---|
| `stock_vectors.tsv` | 股票向量和维度 | 首行维度、证券代码唯一性、向量长度、有限值 |
| `vocabulary.json` | 词表覆盖 | 与向量代码集合一致 |
| `release_manifest.json` | 版本和数据指纹 | 模型版本、数据集 fingerprint、维度、训练范围、接受状态 |
| `nearest_neighbors.tsv` | 人工诊断 | 只用于抽查，不直接作为候选输入 |

`checkpoint.pt` 和 `checkpoints/` 不参与 Atropos 召回。

## 2. 已知输入限制

当前发布清单记录的模型为 `word2vec_skipgram_negative_sampling`，向量维度为 64，词表约 5,359 只。当前评估报告是样本内共现检索诊断，不能作为 R-24 召回效果证据。

向量由 2000–2025 的数据训练得到。本方案将该预训练向量作为固定模型输入，不在 Atropos 内重训或按评价区间重新选择。模型版本、训练范围和数据集 fingerprint 记录在 manifest 中。候选冻结前不得读取 v2 标签。

## 3. 共同候选打分

设信号日 trigger 集合为 `S_T`，股票向量为 `v_s`。每只输入向量先做 L2 归一化：

\[
u_s=\frac{v_s}{\lVert v_s\rVert_2}
\]

零范数、非有限值或维度不一致的向量视为缺失，不参与查询向量。缺失向量的 trigger 仍计入原始 trigger 数量，并在 manifest 中记录 `trigger_count_raw`、`trigger_count_with_vector` 和 `missing_trigger_symbols`。有效 trigger 为 1 只时允许计算，并标记 `single_trigger=true`。只有没有有效 trigger 时才为空池。

基础查询向量使用有效 trigger 向量均值，均值后再次做 L2 归一化：

\[
q_T=\frac{\sum_{s\in S_T^{valid}}u_s}{\left\lVert\sum_{s\in S_T^{valid}}u_s\right\rVert_2}
\]

若均值向量零范数或非有限，该日为空池。候选向量同样使用已归一化的 `u_c`。

候选股票 `c` 的分数为：

\[
score_T(c)=\cos(q_T,v_c)
\]

候选过滤顺序固定为：

1. 保留信号日 PIT 股票池中的证券。
2. 排除 trigger 股票本身。
3. 排除停牌、未上市、已退市和缺少向量的证券。
4. 排除非有限向量和维度不一致的记录。
5. 按 `score` 降序、`symbol` 升序排序。
6. 取前 `K=100`，不足时不补齐。

每条候选必须保存 `signal_date`、`symbol`、`score`、`trigger_version`、`trigger_symbols`、`vector_model_version`、`vector_fingerprint` 和 `rank`。

## 4. Trigger 方案

每个方案单独生成候选和 manifest。trigger 与其他召回路由完全独立，不得读取任何其他路由的候选、排名、分数或发布状态。所有 trigger 只允许使用 T-1 收盘及更早的数据，T 日未来行情和 v2 标签不得参与筛选。T-1 的涨跌停、成交额、换手率、行业和题材成员都必须按当日可见版本重放。

### P0 方案

| 版本 | Trigger 定义 | 关键冻结项 |
|---|---|---|
| `limit_up_close` | T-1 收盘封住当日适用涨停价的股票 | 板块涨跌停规则、ST 处理、首日和复牌日规则 |
| `persistent_strength` | T-3 至 T-1 三个交易日累计收益位于横截面前 10%，且三日内没有跌停 | 三日复权收盘累计收益，前 10% 含边界，跌停规则固定 |
| `abnormal_amount` | T-1 成交额 / T-21 至 T-2 成交额中位数 `>= 2.0`，且 T-1 收益为正 | 至少 15 个有效金额观测，基准窗口明确排除 T-1 |
| `volume_breakout` | T-1 收盘价严格高于 T-21 至 T-2 最高收盘价，且成交额 / T-21 至 T-2 成交额中位数 `>= 1.5` | 至少 15 个有效金额观测，基准窗口排除 T-1，严格突破 |
| `theme_internal_strength` | 同一 PIT 题材内，T-1 收益和成交额排名同时进入前 20% | 题材成员有效期、排名分母、最小题材规模、版本指纹 |

### P1 方案

| 版本 | Trigger 定义 | 关键冻结项 |
|---|---|---|
| `industry_relative_strength` | T-1 个股收益减所属行业指数收益大于 0，且行业内超额收益位于前 20% | 行业指数定义、行业成员 PIT、行业内至少 10 只有效成员 |
| `high_turnover_strength` | 换手率位于横截面前 20%，收益为正，且成交额不低于横截面第 30 百分位 | 换手率来源、横截面分母、成交额下限 |
| `gap_open_close_strength` | T-1 开盘相对前收盘高开至少 2%，收盘位置 `(close-low)/(high-low)` 至少 0.8，且成交额 / T-21 至 T-2 中位数至少 1.5 | 高开和收盘位置阈值固定，基准窗口排除 T-1 |
| `leaderboard_net_buy` | T-1 正式披露且披露时间不晚于 T-1 15:00 的龙虎榜股票，要求 `net_buy > 0`，再取买方净额位于当日披露股票前 20% 的股票 | 披露时间、净额字段、证券映射、修订链、冻结时刻 |
| `breadth_confirmed_strength` | 行业或题材至少 10 只有效成员中，T-1 收益超过 3% 的成员占比至少 40%，再从该组取收益前 20% 的股票 | 成员 PIT、3% 收益阈值、40% 广度阈值、最小成员数 |

`theme_internal_strength` 必须使用 PIT 题材成员。`industry_relative_strength` 和 `breadth_confirmed_strength` 必须使用信号日有效的行业或题材成员。`leaderboard_net_buy` 只有在披露时间早于候选冻结时间时才可使用，采集时间不能替代披露时间。

`limit_up_close` 首版固定按冻结板块规则重建适用涨停价，并以 T-1 的 PIT 名称/状态排除 ST 事件，不计算 ST 专属限价。涨跌停判定使用未复权交易价。普通主板涨跌停比例为 10%，科创板和创业板为 20%，北交所为 30%。上市前 20 个交易日排除，复牌首日也排除，不把复牌首日按普通规则纳入。官方涨停价字段只作为审计对照，不作为主输入。收盘价必须等于重建的适用涨停价，重建值与官方字段冲突时停止该日审计。

`persistent_strength` 在 T-3 至 T-1 窗口内任一交易日出现 ST 状态时，整只股票拒绝，不跳过该日继续计算。这样可以避免把不同涨跌停规则混入同一累计强势窗口。

`persistent_strength` 的三日累计收益、`abnormal_amount` 的 T-1 收益和 `volume_breakout` 的突破价格统一使用同一 PIT 复权口径的 `Bar.adjusted_close()`。成交额仍使用原始成交额。缺少有效复权因子、复权价格非正或非有限时拒绝该证券日，不能退回未复权价格。

首轮登记顺序为 `limit_up_close`、`persistent_strength`、`abnormal_amount`、`volume_breakout`、`theme_internal_strength`。P1 版本在 P0 完成无标签审计后再进入实现。每个版本都要报告 trigger 数量、空池率、股票集中度和与其他 trigger 的重合率。

### Trigger 组合和消融

首轮不把十类 trigger 合成一个未登记的超级篮子。先分别评价单一 trigger，再预注册少量组合消融。`union(A,B)` 定义为两路候选集合去重后的并集，候选分数取两路分数的最大值，再按分数降序、证券代码升序排序。`intersection(A,B)` 定义为同时被两路产生的候选集合，候选分数取两路分数的较小值，再按分数降序、证券代码升序排序。组合成员仍然只能使用 T-1 及更早数据。

`limit_up_close` 必须预先报告与已上线 R-21 的候选重合率、独有候选数、独有命中数和重合后的排序结果。重合候选保留 Word2Vec 分数排序，R-21 独有候选保留 R-21 原排序，R-24 独有候选按 Word2Vec 分数插入。R-24 trigger 本身不得读取 R-21 输出。

### V6 `single_seed`

V6 是向量聚合消融，不是新的 trigger。对任一已登记 trigger 集合，逐个 trigger 股票独立查询向量邻居，再将各邻居分数按最大值聚合：

\[
score_T(c)=\max_{s\in S_T}\cos(v_s,v_c)
\]

它不使用均值向量，能够保留单个主题或单个关联簇的局部关系。V6 只能作为与均值聚合的消融版本，不和十类 trigger 合并为一个主路。

## 5. 推荐实施顺序

1. 先实现 P0 的 `limit_up_close`、`persistent_strength`、`abnormal_amount`、`volume_breakout` 和 `theme_internal_strength`。
2. 比较五类 P0 trigger 的规模、重合和候选质量，检查 trigger 定义是否主导结果。
3. 再实现 P1 的 `industry_relative_strength`、`high_turnover_strength`、`gap_open_close_strength`、`leaderboard_net_buy` 和 `breadth_confirmed_strength`。
4. `single_seed` 只作为向量聚合消融，不能替代独立 trigger 版本。

首轮主版本登记为 `r24_word2vec_limit_up_close`，其余 trigger 作为预注册独立对照。不得从十类 trigger 或其组合中挑选最好的结果作为正式结论。该主版本不是因为实现容易而默认优先上线，必须完成 R-21 重合和独有增量检查。

## 6. 产物和接口

建议新增候选适配器：

```text
src/recall/recall_r24_word2vec.py
```

适配器职责：

- 读取 `stock_vectors.tsv` 和 `release_manifest.json`。
- 校验文件哈希、维度、证券代码和向量有限值。
- 接收 `signal_date`、PIT 股票池和 trigger 输入。
- 返回稳定排序的候选列表及诊断字段。
- 不读取标签，不访问 checkpoint，不修改向量文件。

建议输出结构：

```text
output/recall_pipeline/<run_id>/recall/r24_word2vec/<trigger_version>/
  YYYYMMDD.csv
  manifest.json
  input_fingerprint.json
```

候选 CSV 至少包含：

```text
signal_date,symbol,score,rank,trigger_version,trigger_count,trigger_symbols,vector_model_version
```

`manifest.json` 必须冻结并记录：

```text
trigger_version
trigger_asof = T-1 close
trigger_parameters
window_start_rule = T-21
window_end_rule = T-2
top_quantile = 0.20
minimum_valid_observations = 15
vector_normalization = l2_each_then_l2_mean
zero_norm_policy = reject
missing_trigger_policy = count_raw_and_allow_single_valid_trigger
single_trigger_policy = allow_and_mark_single_trigger
candidate_limit = 100
combination_rule
holm_family = r24_word2vec_trigger_family
baseline_routes_for_evaluation_only
```

所有百分位使用当日有效股票池或当日有效行业/题材成员计算，排名并列按证券代码升序稳定处理。除 `limit_up_close` 的板块规则外，本方案不得以模糊的“强势”“放量”或“接近高点”替代已登记数值。

## 7. 无标签审计

候选生成前必须完成：

- 向量文件完整性和哈希审计。
- 向量词表与 PIT 证券代码映射覆盖率。
- 每日 trigger 数量、空池率和异常集中度。
- trigger 股票是否被错误召回。
- 不同 trigger 版本的重合率。
- 预训练模型版本、训练范围和评价信号日的固定输入关系。
- 停牌、上市年龄、退市状态过滤覆盖。
- 向量缺失按日期和证券状态分组统计，不能静默补零。

2000–2025 全量预训练向量可以作为固定输入进入适配器和无标签审计。正式 v2 回测仍需先完成候选冻结、输入指纹登记和本方案的无标签审计。

## 8. 统一评估

通过无标签审计后，各 trigger 版本分别在当前六路正式基线之外进行评估，使用每日最多 500 只候选和 v2 标签。R-24 trigger 生成过程不能读取这六路输出，六路只在最终评估合并阶段作为比较基线。报告必须包含：

- 单路候选数、Precision、Recall、F1、Lift。
- 基线并集与加入 R-24 后的自然扩容结果。
- 独有候选精度、独有命中和重合率。
- 等数量随机扩容的命中、Recall 和 F1 优势及 95% 区间。
- 年度和 252 日滚动稳定性。
- 命中 `recall_target=true` 候选的五日收益和有效观测数。
- 训练向量版本、数据集 fingerprint、trigger 版本和候选文件哈希。

R-24 的上线候选至少需要新增有效命中达到预登记门槛、合并 Precision 不超过容忍度、随机扩容三项优势区间下限均为正，并完成独立区间验证。Word2Vec 样本内的近邻准确率、余弦相似度均值和 MRR 不能代替召回层评估。

### 多重检验登记

所有检验在读取 v2 标签前登记为同一个 Holm 校正族：

```text
r24_word2vec_trigger_family
```

该检验族包含十个单一 trigger、预注册的 union/intersection 组合、均值查询向量与 `single_seed` 最大相似度消融，以及每个版本的随机命中、随机 Recall 和随机 F1 优势检验。组合数量在 manifest 中显式列出，禁止在结果产生后新增组合。所有 p 值使用同一检验族做 Holm 校正，不能按 trigger 分拆成多个独立族后择优汇报。

若某个 trigger 因数据阻塞无法生成候选，报告其 `not_tested_data_blocked`，不把缺失结果当作零效果，也不从校正族中事后删除该假设。

## 9. 当前决定

Word2Vec 文件可以作为研究阶段的直接输入，不需要在 Atropos 内重新训练。当前先完成适配器设计、十类 trigger 的无标签审计和 P0 trigger 候选生成。未完成时间切分和输入审计前，不标记为 published，不接入正式生产召回池。

## 10. 龙头事件探索

下一轮群体扩散与补涨版本的时间边界、滚动向量和实验登记见[独立详细设计](r24_market_diffusion_triggers.md)。

The `leader_event` trigger is registered with frozen parameters for the next
unlabelled audit. It requires a T-1 limit-up close, amount at least 1.5 times
the T-21..T-2 median, positive T-3..T-1 adjusted return, no more than two
limit-up closes in that 20-session window, and top-quintile return and amount
within the PIT sector. The daily seed basket is capped at 20 symbols.

The adapter includes exploratory `consensus` aggregation, which requires cosine
support from at least two valid seeds. The 2021-2025 pilot used historical
industry membership intervals and mean aggregation in a research runner.
Coverage of the full industry universe and equivalence to the adapter remain
unverified. The pilot produced candidates on 33 of 1,207 mature dates. Against
the six published routes at B=500, its random hit advantage was -0.003 per day
(95% CI [-0.078, 0.071]) and random F1 advantage was -0.021 percentage points.
The consensus variant remains unevaluated. Keep R-24 exploratory.
