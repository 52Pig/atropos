# 二期召回策略需求清单：股票关联关系挖掘

[各期索引](README.md#召回策略需求池) · [一期需求](STRATEGY_DEMAND_POOL.md) · [召回评估标准](../RECALL_EVALUATION.md) · [统一实验口径](EVALUATION_METHOD.md)

二期独立研究股票之间的历史关联关系，重点检验同题材或同一交易日共同走强的股票是否能提供独立召回增量。原一期 R-24 已整体移入本期。该需求规模较大，先完成关系数据和 PIT 成员审计，再冻结单一方法和参数，不直接并行实现全部模型。

## 需求总览

| 编号 | 方向 | 优先级 | 研究状态 | 首要对照 |
|---|---|---|---|---|
| R-24 | 股票关联关系挖掘 | P0 | **已结题：`closed_research_failed_increment`**。Word2Vec、群体扩散和方向性关系路线均完成严格时点复验，固定预算未形成正向净增量 | 六路正式基线、等量随机、无向量行业与量价规则 |

Word2Vec 直接依赖和 trigger 版本的实施方案见 [R-24 Word2Vec 召回实施方案](r24_word2vec_implementation.md)。

## 研究方法

首轮登记 13 种方法，分别生成候选和评价，不把不同模型预先合成为一个分数。

| 方法 | 优先级 | 关系构造 |
|---|---|---|
| ItemCF | P0 | 根据历史共同走强次数计算股票相似度，从当日触发股聚合候选 |
| Swing | P0 | 降低普涨交易日对共同出现关系的支配 |
| ALS | P0 | 分解“题材交易日 × 股票”隐式反馈矩阵 |
| FP-Growth | P0 | 挖掘“当日走强集合 → 次日跟随股票”的带日期偏移规则 |
| 聚类 | P1 | 按历史量价特征分组后召回相关成员 |
| BPR-MF | P1 | 学习同题材走强股相对未走强股的排序 |
| Word2Vec | P1 | 用同日走强共现学习股票向量 |
| 双塔模型 | P1 | 编码当前触发集合和候选股票，按向量相似度召回 |
| Transformer | P1 | 建模题材内量价事件序列 |
| SASRec | P1 | 用因果序列预测下一日跟随成员 |
| LightGCN | P2 | 在题材交易日与股票二部图上传播关系 |
| GraphSAGE | P2 | 聚合股票节点与历史题材关系邻居 |
| PinSage | P2 | 在关系图上随机游走采样候选 |

## 共享基础数据层

13 种方法共用以下基础数据，不允许每个模型单独从原始文件临时拼接关系。基础数据先按交易日和版本冻结，再生成方法专属训练视图。

### 1. 题材成员 PIT 表

每行表示一个证券在某个题材中的有效关系。

```text
theme_id
symbol
valid_from
valid_to
first_seen_at
source_id
revision_id
source_fingerprint
mapping_quality
```

只保留 `valid_from <= signal_date < valid_to` 的成员。缺少生效时间、稳定证券 ID 或版本指纹时拒绝该关系，不使用当前题材成员回填历史。

### 2. 证券日行情表

沿用项目现有 PIT 日线 schema，不复制另一套行情文件。

```text
trade_date
symbol
open
high
low
close
volume
amount
adj_factor
is_suspended
listed_at
delisted_at
```

从这张表派生过去收益、成交活跃度、波动率、突破和回撤等触发特征。派生值只使用信号日及以前的交易日。

### 3. 题材交易日事件篮子

这是所有关联方法的核心共享表。一行表示某题材在某个交易日的走强事件，以及当日满足冻结条件的股票集合。没有走强的成员不写进事件篮子，避免把“未走强”误当成负反馈。

```text
trade_date
theme_id
members_asof
trigger_type
trigger_threshold_version
triggered_symbols
member_revision_fingerprint
feature_cutoff
source_fingerprint
```

`triggered_symbols` 是稳定排序后的证券列表。走强条件、阈值和成员版本必须在读取标签前冻结，不能用未来达标结果选择篮子成员。

从事件篮子按需派生：

- 两两共现对，用于 ItemCF、Swing、FP-Growth 和图模型。
- 有序上下文序列，用于 Word2Vec、Transformer 和 SASRec。
- 正样本与可交易未触发成员，用于 BPR、ALS 和条件概率估计。

因此原始层不需要 `symbol_a`、`symbol_b`、`event_a`、`event_b` 或重复的“是否走强”字段。

### 4. 关系统计版本

从原始共现事实表按训练截止日生成多个预登记关系版本。每个版本单独建 manifest、单独评价，不能在看标签后选择统计口径。

| 版本 | 计算方式 | 适用问题 |
|---|---|---|
| `cooccur_count` | 统计历史上同题材、同交易日同时触发的次数 | 最简单的共同走强频次 |
| `theme_normalized_count` | 共现次数除以两只股票共同有效成员日或共同题材日 | 排除成员暴露天数差异 |
| `jaccard` | 共现次数除以两只股票各自触发次数之和减去共现次数 | 衡量集合相似度 |
| `cosine` | 共现次数除以两只股票各自触发次数乘积的平方根 | ItemCF 的频次归一化 |
| `conditional_ab` | `A` 触发后 `B` 触发的次数除以 `A` 的有效触发次数 | 方向性跟随概率 |
| `lift` | `P(A,B) / (P(A)P(B))` | 排除普遍活跃股票的共同出现 |
| `time_decay_count` | 对每次共现按距信号日的交易日间隔做预登记衰减 | 近期关系是否更有效 |
| `swing_weight` | 对包含同一股票对的历史交互按交互集合大小降权 | 减少普涨日造成的虚假关联 |

`cooccur_count`、`theme_normalized_count`、`jaccard`、`cosine` 和 `lift` 是无方向版本。`conditional_ab` 是有方向版本，必须明确训练窗口、方向和最小分母。`time_decay_count` 的衰减函数和半衰期必须在审计前冻结。所有版本都要求最小共现次数、最小有效分母和异常大交互日处理规则。

关系统计 manifest 至少记录：

```text
relation_version
formula_version
train_start
train_end
decay_parameter
minimum_cooccurrence
minimum_denominator
theme_size_cap
source_fingerprint
```

### 5. 关系边表

关系边由某个已冻结的关系统计版本生成，供 ItemCF、Swing、图模型和相似度模型复用。边表必须携带 `relation_version`，禁止不同版本混合。

```text
train_end_date
source_theme_id
source_symbol
target_symbol
cooccur_count
weighted_support
last_cooccur_date
edge_method
edge_fingerprint
```

每个信号日只能读取 `train_end_date < signal_date` 的边。不同方法可以使用不同权重，但不能改变关系的历史可见范围。

### 6. 方法训练视图

在共享表之上生成轻量方法视图：

| 方法 | 共享基础数据 | 方法专属加工 |
|---|---|---|
| ItemCF | 事件篮子、关系边表 | 余弦相似度和触发股聚合，作为可解释关系基线 |
| Swing | 事件篮子 | 共同交互惩罚和 Swing 权重 |
| ALS | 事件篮子、可交易成员 | 题材交易日 × 股票稀疏矩阵分解 |
| FP-Growth | 事件篮子 | 支持度、置信度和提升度 |
| 聚类 | 证券日行情、题材成员表 | 历史量价向量和簇内召回 |
| Word2Vec | 事件篮子 | 同日共现上下文和股票向量 |
| BPR-MF | 事件篮子、可交易成员 | 正负样本对和排序训练 |
| Transformer/SASRec | 事件篮子、交易日历 | 按日期排序的事件序列 |
| GraphSAGE/LightGCN/PinSage | 关系边表、题材成员表 | 图快照、邻居采样和消息传播 |

### 7. 方法去重和优先级

ItemCF 和 Word2Vec 使用同样的事件篮子输入，但不是两套数据工程。ItemCF 直接统计共现相似度，提供可解释的低复杂度基线；Word2Vec 学习低维向量，能够表达间接关系和多跳相似度。研究时先运行 ItemCF 作为基线，只有 Word2Vec 在相同事件篮子、相同时间切分下提供独有增量，才继续投入后续图模型和深度序列模型。若 Word2Vec 只是复现 ItemCF 的候选，停止更复杂模型，不把方法数量当成独立证据。

### 8. 共享审计和产物

基础层必须单独生成 manifest，记录源文件哈希、成员版本、证券映射覆盖、每日交互数量、缺失原因和训练截止日。每个方法的候选文件只引用基础层 fingerprint，不复制或修改基础数据。基础层未通过 PIT 审计时，所有方法统一停止，不分别绕过数据门槛。

## 数据和时间边界

输入必须包含按历史日期可重放的题材成员、生效时间、证券稳定 ID、日线量价、交易日历和证券状态。T 日只能使用 T 日收盘前已知的成员和历史关系，训练、共现统计和图快照均不得使用当前成员名单倒推历史。题材成员缺失、版本不明或生效时间晚于信号日时，证券日拒绝，不补零。

## 研究顺序

先做题材成员 PIT 覆盖和版本审计。通过后优先实现 ItemCF、Swing、ALS 三个 P0 对照，再决定是否进入 FP-Growth、聚类和模型方法。每个方法单独加入正式六路基线，按 B=500 评估单路独有候选、Precision、Recall、F1、Lift、等数量随机命中/Recall/F1 优势、年度稳定性和 252 日滚动窗口。

## 方法评审结论

按当前研究目标和数据条件，13 种方法不应全部投入。

| 方法 | 评审决定 | 理由 |
|---|---|---|
| ItemCF | **P0，优先尝试** | 直接使用事件篮子，解释清楚，能作为所有复杂关系模型的共现基线 |
| Swing | **P0，优先尝试** | 对普涨日降权，正好检验关系是否只是市场整体走强造成 |
| 条件概率/提升度 | **P0，作为统计对照** | `conditional_ab` 和 `lift` 能分别检验方向性跟随与独立信息，成本低 |
| FP-Growth | **P1，条件尝试** | 适合多股票组合规则，但规则数量容易爆炸，必须先限制题材规模、支持度和规则长度 |
| ALS | **P1，条件尝试** | 这是隐式反馈矩阵分解，不是有标签监督学习；需要足够多历史题材交易日，且容易复现活跃度和题材规模 |
| Word2Vec | **P0，首轮主探索** | 直接消费事件篮子，工程实现快，适合先验证股票共现向量是否有用；必须与 ItemCF 对照独有增量 |
| BPR-MF | **暂缓** | 依赖稳定负样本和大量历史交互，当前题材成员 PIT 尚未确认，容易把缺失当负例 |
| 聚类 | **暂缓** | 聚类的是量价相似性，不是股票关联关系，容易重复动量、低波和活跃度路线 |
| Transformer | **暂缓** | 参数量和过拟合风险高，必须先证明简单统计方法有独立增量 |
| SASRec | **暂缓** | 同一交易日股票集合没有天然顺序，序列排列会引入人为信息 |
| GraphSAGE | **暂缓** | 需要稳定的历史图快照，复杂度高于当前数据证据能支持的范围 |
| LightGCN | **暂缓** | 依赖完整二部图和时间切分，无法解决成员数据缺失问题 |
| PinSage | **暂缓** | 随机游走和邻居采样增加复杂度，研究收益不如先做 ItemCF/Swing |

首轮实际做五个版本：`word2vec`、`itemcf`、`swing`、`conditional_ab` 和 `lift`。Word2Vec 是主探索，ItemCF 是可解释基线，后三者是统计对照。它们共享同一事件篮子和同一历史切分。只有 Word2Vec 相对 ItemCF 显示独有增量，才开启 FP-Growth 或 ALS。BPR、聚类、Transformer、SASRec 和图模型不作为首轮并行路线。

## 历史状态和停止条件

## R-24 后续方向性关系审计（2026-12-26，已结题）

R-24 的最后一轮登记为 `conditional_ab`、`lift` 和 ItemCF 对照。事件篮子由现有 PIT 日线按冻结量价规则生成，完成候选冻结后读取 v2 标签。该轮已完成严格时点回放，二期关系召回研究随之结束。

2026-12-26 的早期回放曾显示 `lift` 正向结果，但随机 F1 区间跨零。该结果随后被严格时点复验覆盖，不再作为有效发布依据。`conditional_ab` 区间跨零，ItemCF 固定预算净损失，均已停止。

2016–2020 的早期独立验证也曾显示 `lift` 正向，但随机 F1 区间仍跨零。该结果同样被严格时点复验覆盖，不进入影子运行或发布。

严格时点复验发现此前 `lift_top30` 把尚未完成 T+1 至 T+3 观察窗口的历史事件提前写入关系边，原先正向结果存在未来信息泄漏。修正后 2021–2025 固定预算净增命中为 -1.586 只/日，2016–2020 为 -1.313 只/日，`lift_top30` 的 `published` 标记已撤回并结题归档。原始 `lift`、`conditional_ab` 和 ItemCF 同步停止推进。

R-24 已完成严格时点回放，当前状态为 `closed_research_failed_increment`。不再生成候选、不读取新标签、不进入影子运行。结论针对策略增量失败，不是数据阻塞。关系特征和量价确认字段仅保留为排序模型研究素材。
