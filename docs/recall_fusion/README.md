# 多路召回融合层详细设计

**强制评价规范。** 所有召回融合方法的设计、优化、实现、评审和回测都使用 AweKit 的 `recall-fusion-backtest-report`。只说“融合回测报告”也适用。技能源位于 AweKit 的 `skills/quant/recall-fusion-backtest-report/SKILL.md`，由目录安装，不复制到本项目。详见[评价要求](EXPERIMENTS.md)。

版本 0.2 · 实施规格，尚未接入运行。先交付 F00，随后独立交付 F01 和诊断，再评估 F02–F05。F06–F11 按依赖单独立项。各实验参数及准入线为本版预登记提案，未经批准不得切换正式基线。

| 必读配套规格 | 交付范围 |
|---|---|
| [工程契约与验收](IMPLEMENTATION.md) | 读取九路、冻结身份、生成文件、排序消费、失败处理及测试 |
| [诊断与实验计划](EXPERIMENTS.md) | 八项诊断、F00–F11 算法、容量实验、统计与下游验证 |

## 1. 目标与边界

```text
召回 A ─┐
召回 B ─┼─ 各路独立文件 → 融合 → 冻结候选池 → 排序 → 排名 → 仓位管理
召回 … ─┘                  └─ 只读副本 → 离线融合评价
```

同一信号日内各路可以并行。全部指定通路交付并通过校验后，融合才能开始。排序等待融合完成，仓位管理等待排序完成。不同阶段可以分开重放，不依赖同一进程或共享内存。沿用已有 Stage 1、2、3 编号，在召回与排序之间增加独立的 `fusion` 阶段标识。

| 阶段 | 负责决策 | 禁止事项 |
|---|---|---|
| [召回](../recall/README.md) | 每路独立生成原始排名和分数 | 依赖其他路完成顺序、覆盖别路文件 |
| 融合 | 统一证券标识、记录多路证据、决定哪些股票获得排序资格 | 引入并集外股票、读取未来标签、修改原始排名、分配仓位 |
| [排序](../ranker/README.md) | 在指定池内用当时可见特征产生最终排名 | 重新合并、二次执行融合预算、静默换池 |
| 仓位管理 | 根据排名和账户约束决定持仓 | 反向修改候选池 |

独立性指可以用同一批已冻结的逐路名单反复比较融合方法，不重新跑九路。融合名次只解释入池次序。排序模型的 Top N 与融合预算 B 分别配置。

## 2. 现状与问题规模

当前 [轮询函数](../../src/recall/combine.py) 在多个入口被调用。

| 入口 | 现状 | 迁移要求 |
|---|---|---|
| [联合流水线](../../src/backtest/recall_pipeline/pipeline.py) | Stage 2 内按通路名称排序后轮询，随后把各路分数交给模型 | 将融合移到排序前，保留同一股票的所有通路分数 |
| [召回评价](../../src/backtest/recall_pipeline/multi_route_metrics.py)和[增量评价](../../src/backtest/recall_pipeline/incremental_evaluation.py) | 按试验指定通路顺序，先截断再关联评价池 | 每个对照绑定自己的融合池，禁止看标签后补位 |
| [独立排序池](../../src/backtest/rank_output.py) | 按配置顺序，映射稳定 ID 后轮询，绑定 6,301 日及 B≤500 | 保留旧池，新增读取融合产物的接口，按请求区间验收 |

**历史基准。** 取本机 `output/recall_pipeline/n08_n14_history_v1/n08_lightgbm/evaluations/` 的 `manifest.json`、`recall_report.csv` 中 `baseline_plus_n08_lightgbm` 及 `incremental_diagnostics.json` 中 `n08_lightgbm`。2021–2025 年共 1,207 个成熟日，以下为旧回测结果，尚未用新层重放。

| 日均指标 | 原始去重并集 | 轮询 B=500 |
|---|---:|---:|
| 候选数 | 627.80 | 500.00 |
| 评价有效数 | 626.19 | 498.62 |
| 命中目标 | 109.83 | 87.59 |

日均目标 725.35 只，其中约 615.52 只未进入任何通路，约 22.24 只进入并集后被截断。固定输入时，融合只能改善后一部分。22.24 是事后损失，不能当作预期增益。旧版日等权 Precision 17.568%、Recall 13.680%、F1 13.707%。不可用日均命中除以日均目标替代日等权 Recall。

## 3. 源码、配置与产物归属

项目根目录为 `D:\tool\pycharm_workspace\atropos`。下列模块和命令为开发规划。

```text
src/
  recall/                     现有各路召回
  recall_fusion/
    __init__.py               对外提供 fuse_day、build_pool、verify_pool
    contracts.py              配置、输入输出类型、校验规则
    catalog.py                只读加载目录清单及逐路名单
    policies.py               轮询、全并集、RRF 等纯函数
    pipeline.py               日期调度、落盘、校验与恢复
    diagnostics.py            逐路、共识与容量分析
    evaluation.py             仅读冻结产物和评价数据，不被生成路径导入
  ranker/                     排序
  portfolio/                  仓位管理
config/recall_fusion.example.json
tests/recall_fusion/
docs/recall_fusion/README.md
```

首版只抽取候选轮询逻辑。`recall/combine.py` 中的因子加权逻辑不迁移。旧轮询函数保留兼容转发，核心算法只有一份。融合不导入排序、仓位或训练代码。遵守[项目边界](../PROJECT_BOUNDARIES.md)，如后续开发学习型融合，quant_etl 生产样本，Hephaestus-Forge 训练导出，Atropos 只负责推理和评价。

### 3.1 只读输入

```text
output/recall_pipeline/baseline_catalog/2000_2025/
  catalog.json
  routes/<route_name>/
    route_manifest.json
    holdings/YYYYMMDD.csv
```

1. 从 [召回配置](../../config/recall_pipeline.example.json) 的有序 factors 中只取 published，冻结名称、版本、状态与先后次序。目录扫描顺序、线程完成顺序、字母排序都不能改变次序。研究对照显式指定有序名单和不可变输入清单，禁止自动纳入未发布路由。
2. 九路基准顺序固定为 `momentum_60_skip_1`、`intraday_price_elasticity_ols`、`r10_trend_band`、`r22_v03_f010_percentile`、`r22_v03_f008_reverse`、`r21_other_months_excluding_same_month`、`n12_h1_range_expansion`、`n13_5258_tail`、`n08_lightgbm`。每路现有上限 100。保留原始文件，既不拼回召回目录，也不覆盖。
3. 对照 PIT 日历逐日检查覆盖。九路共同区间 2016-01-04 至 2025-12-31，共 2,430 日。2000–2015 只有八路，申请九路必须失败并列出缺失通路及日期。需要全历史对照时另行冻结八路全期池，禁止自动降级或混报。
4. 读取现有 CSV 表头 `date,symbol,factor,factor_status,factor_version,score,rank,side`。按 UTF-8 读取，允许 BOM，证券代码按六位字符串保留前导零。每行日期、名称、版本、状态须与清单一致，方向为 long，分数有限，名次为从 1 连续的唯一正整数，按 rank 排列。只含表头代表合法空池，文件缺失、零字节、超限、重复证券或哈希不符均失败。按清单校验每个请求日的文件，缺失只报告，不触发召回重算。
5. 联合流程现有 `holdings/<factor>/YYYYMMDD.csv` 通过独立读取器适配同一内存契约，必须有已完成的上游清单。每次运行只选一种输入来源。
6. 证券映射只用 T 日已生效且当时可见的版本。保留原始 symbol，跨路按 security_id 去重。同一路多个代码映射到一个 ID、未知映射或一对多歧义均写出异常并阻止正式交付。仅复现旧报告时允许显式使用原代码键，单独标记且不得发给正式排序。历史映射证据不足时标记研究回放。

### 3.2 独立输出

```text
output/recall_fusion_pipeline/
  pools/<pool_id>/
    manifest.json
    days/YYYYMMDD/
      candidates.parquet       唯一交付给排序的入选名单
      union.parquet            所有去重证券及保留、截断决定
      evidence.parquet         每只证券在每一路的原始证据
      audit.json               数量、输入输出哈希、异常、时点
  staging/<run_id>/            未完成的临时产物和错误报告
  diagnostics/<analysis_id>/   无标签或隔离标签分析
  policies/<artifact_id>/      只存历史统计权重及清单
  evaluations/<evaluation_id>/
    manifest.json
    daily.csv
    summary.json
    report.html
output/rank_pipeline/          既有排序池、排序结果及排序报告
```

融合池与召回、排序均分开存储。同日不同策略或预算使用不同 pool_id。排序不再存第二份融合全集。原有 `output/rank_pipeline/pools/` 仅供历史兼容，已交付池不搬迁。新增的融合池归属需要在实现时同步更新项目约束及[排序交付文档](../ranker/DELIVERY.md)。

### 3.3 文件契约 v1

Parquet 使用 Zstandard 压缩。空池写同一 schema 的零行文件。每个池中，证券主键为 (signal_date, security_id)，来源明细再加 route_name。以下字段默认非空。

| 文件 | 字段与类型 | 约束 |
|---|---|---|
| candidates | signal_date、security_id、symbol、pool_id、as_of 均为 string，pool_rank 为 int64，routes 为 list<string>，route_ranks 为 list<int64> | 兼容现有排序池字段。日期 YYYYMMDD，as_of 含时区。按 pool_rank 从 1 连续。两数组按冻结通路次序一一对应，包含所有来源 |
| union | signal_date、security_id、symbol、decision 为 string，fusion_rank、support_count、best_rank 为 int64，fusion_score 为可空 float64，selected 为 bool | 全集按 fusion_rank 排列，decision 仅 kept 或 budget_cut。无连续分数的方法写 null。入选行的 fusion_rank 等于 pool_rank |
| evidence | signal_date、security_id、symbol、route_name、route_version、side 为 string，route_index、rank 为 int64，score 为 float64 | 每条原始记录一行，按 route_index、rank 排列。不同通路分数禁止直接混加 |
| audit | JSON | 每路原始数、独有数、空池、重复股次、并集大小、各路保留数和首次贡献数、截断数、未映射数、文件哈希、输入截止与生成时间 |

排序按指定 pool_id 读 candidates。旧的 `ranker.score({symbol: {factor_name: score}})` 还需用入选 ID 过滤 evidence 恢复原始分数字典，不得把落选股票传入，不用融合分数冒充原始分数。若来源代码不同，用信号日有效的标准代码展示，来源代码保留在 evidence。排序模型缺特征按排序契约报错或记录缺失，禁止向后递补候选。

## 4. 融合算法

### F00 等权轮询，首版兼容基准

先读取全部路由构建 evidence，再按以下顺序构建完整并集。即使某只股票已入选，也要保留其余路由对它的证据。

```text
seen = 空集合
ordered = 空列表
对 k 从 1 到当日最长名单长度
    按清单先后遍历每一路
        若没有第 k 名则跳过
        若第 k 名的 security_id 已出现则跳过，本轮不再向下补取
        否则登记 seen，并把该 ID 放入 ordered 末尾
按顺序编号 fusion_rank
取 ordered 前 min(B, 并集大小) 只，其他标记 budget_cut
```

例如 A 路为 [甲,乙,丙]，B 路为 [甲,丁,戊]，C 路为 [己,乙]，预算 4。首轮得到甲、己，第二轮得到乙、丁，第三轮为丙、戊。入选甲、己、乙、丁，甲保留 A1、B1 两条证据，乙保留 A2、C2。若 B=3，乙先于丁入选。此例同时验证重复跳过、名次优先与最后一轮通路顺序。

### F01 全并集，容量对照

沿用 F00 顺序，明确设置 `policy=union_all, budget=null`，逐日交付全部去重证券。此模式只用于研究，不能与 B=500 等预算比较混报。原排序入口限制 500，只有下游声明支持可变长度并通过资源与掩码测试后才可接入。禁止隐式截回 500。

### F02 倒数排名融合，首个优化实验

每只股票的分数为 `sum(1 / (60 + rank_i))`，只对选中该股的通路求和。按冻结路序用 float64 累加，不做展示舍入后再排序。按分数降序、最佳名次升序、最佳名次所在最早通路序号升序、security_id 字典序升序打破并列。K=60 为首轮预登记值，禁止根据本轮评价挑选。与 F00 使用相同并集及 B=500，报告高重合通路重复投票的影响。

### F03–F11 研究接口

F03 共识、F04 历史精度和 F05 名次段命中率用于第一批对照。其余方向分别研究独有贡献、相关性、市场状态、多样性、动态容量和学习型融合。具体公式与依赖见[实验计划](EXPERIMENTS.md)。F00–F03 可完全无标签生成。需要历史监督的策略只接收已冻结、严格按时间生效的制品，禁止在线回读评价表。

## 5. 运行、冻结与恢复

建议配置文件位于 `config/recall_fusion.example.json`。相对路径按配置文件所在目录解析，输出解析后必须在本仓库指定目录内。

```json
{
  "schema_version": 1,
  "recall_config": "recall_pipeline.example.json",
  "source": "baseline_catalog",
  "scope": "published",
  "start": "2021-01-04",
  "end": "2025-12-31",
  "calendar_manifest": "<只读交易日历清单>",
  "identity_manifest": "<只读历史证券映射清单>",
  "mode": "historical_replay",
  "policy": "round_robin",
  "policy_version": "1.0.0",
  "budget": 500,
  "output_root": "../output/recall_fusion_pipeline"
}
```

示例中的两个占位值须替换为实际版本清单。生产模式必须另行指定当日截止时刻及可用时间证据。兼容旧配置时读取 `recall_pipeline.max_merged_candidates`，显式设置冲突应失败。研究对照使用独立实验配置并登记预算，不能改正式配置。

拟扩展现有 CLI，以下为接口约定，当前不可执行。

```text
atropos-recall-pipeline fusion --config <融合配置>
atropos-recall-pipeline fusion-verify --config <融合配置> --manifest <融合池清单>
atropos-recall-pipeline fusion-diagnose --config <融合配置> --manifest <F00清单> [--dataset <v2清单>]
atropos-recall-pipeline fusion-evaluate --config <融合配置> --plan <冻结计划> --baseline <F00清单> --candidate <实验清单> --dataset <v2清单>
atropos-recall-pipeline rank --config <流水线配置> --fusion-manifest <融合池清单>
```

1. **冻结输入。** 固定配置、代码版本、策略参数、有序路由及版本、日历、证券映射、日期范围、截止规则和输入哈希。将这些内容规范化为 UTF-8 JSON，键排序、数组保序，不包含本机绝对路径或运行时间。SHA-256 全值作为池身份，目录名使用策略名、日期范围及摘要前 16 位，碰撞须校验全值。
2. **校验每个交易日。** 以当日截止时间为界，只允许已交付且可用的输入。as_of 表示信号可用截止，generated_at 表示实际构建时间，两者均带时区。历史模拟时点不能代替供应商实际送达证据。缺证据的历史池只允许研究，正式模式拒绝。全期清单哈希仅用于追溯，不能参与打分、筛选或打破并列。
3. **生成与自检。** 先写 staging，逐日验证原始行数等于 evidence 行数，去重数等于 union 行数，保留数与截断数之和等于去重数，candidates 等于入选行，所有入选证券都能还原来源。生成路径只接收召回名单、映射、日历及冻结策略参数。
4. **交付。** 写入 manifest 的 schema_version、pool_id、完整身份摘要、输入快照、策略及预算、预期和完成日期、逐日文件相对路径、大小、行数、SHA-256、审计汇总、模式及完成状态。全部通过后同卷原子发布，排序只接受完整且校验通过的清单。逐日运行可用单日池，跨日研究一次冻结一个区间。
5. **恢复。** 同身份已有池只读复核，不覆盖。中断后仅复用输入摘要、算法版本、输出哈希均一致的已完成日期。其他日期重新生成。缺文件、映射异常、清单不一致时返回非零，列出日期、路由、路径和原因。不得回退昨日池或触发其他阶段重跑。
6. **下游失效。** 排序清单绑定 pool_id 和融合 manifest 哈希，仓位清单绑定排序清单。调整融合方法只生成新池及新下游结果。只改排序不得重算融合，只改仓位不得重算排序。旧产物保留供复核。

## 6. 评价与发布判据

先无标签验收，再冻结全部对照池与评价计划，最后独立加载 v2。评价进程对池只有读权限。不得用目标真假、未来收益、未来停牌或标签是否成熟反向改变名单。选股当日可交付的所有日期都应生成池，成熟日限制只在评价阶段应用。

设 U 为当日去重并集，S 为入选池，V 为 v2 有效评价池，Y 为其中的目标集合。A 为同日 F00，C 为待测方案。所有集合按同一证券键关联。

| 指标 | 逐日定义 |
|---|---|
| 路由未覆盖目标 | `len(Y - U)`，融合无法找回 |
| 截断丢失目标 | `len((U - S) ∩ Y)` |
| 目标保留率 | `len(S ∩ Y) / len(U ∩ Y)` |
| 截断损失率 | `len((U - S) ∩ Y) / len(U ∩ Y)` |
| 候选压缩率 | `1 - len(S) / len(U)`，按实际发送数统计 |
| 压缩效率 | 目标保留率除以候选保留率 `len(S) / len(U)`，大于 1 表示目标保留比例超过候选保留比例 |
| Precision、Recall | `len(S ∩ Y) / len(S ∩ V)`、`len(S ∩ Y) / len(Y)` |
| F1 | `2 × 命中数 / (有效候选数 + 目标数)`，与现有 v2 逐日公式一致 |
| 新增命中、挤出命中 | `len((C - A) ∩ Y)`、`len((A - C) ∩ Y)` |
| 净增命中 | 新增命中减挤出命中，必须等于两池命中数之差 |
| 截断代价 | 分路及名次段统计保留、截断、独有目标损失，多路共同命中按证券去重 |
| 输入质量 | 各路数量、空池日、重合率、映射失败、有效数、无效数和预算填满日 |

分母为零的比率标记不可用并报告有效天数。对无效候选不补位。以日等权为主，补充全期总量比并单列。分别报告年度、252 日滚动、共同满额日及全期。比较固定预算用同日配对差，按连续 20 个交易日移动区块有放回抽样 2,000 次，种子 20261229，报告 2.5% 与 97.5% 分位。候选生成不使用这些统计。

- **主比较** 为 F02–F05 各自对 F00，B=500，每天必须同输入、同映射、同并集、同发送数。主指标为日均净增命中，辅以精度、召回率、F1、目标保留率和年度稳定性。任一不一致停止等预算比较。
- **容量诊断** 为 F00 的 B=300、400、500、600 及 F01 全并集，分别报告增加的有效候选、边际精度、排序输入行数、运行时及峰值内存。若后续评价下游价值，须固定同一排序模型和 Top N，在独立排序报告比较。融合报告不混入仓位、账户净值。
- **建议评审门槛** 为完整性与未来篡改测试全部通过，同预算净增命中 95% 区间下限大于零，日均精度、召回率、F1 不下降。多种优化并行选型时预先登记检验族并做 Holm 校正。门槛须在读标签前冻结。历史区间已参与分析，只作回放，独立前向样本通过后再评审切换，不能自动替换 F00。

## 7. 实施步骤与验收

| 步骤 | 交付与通过条件 |
|---|---|
| 1. 锁定对照 | 固定九路版本、原始顺序、B=500、日历、旧 CSV 报告和版本指纹。把联合流水线字母序、评价登记序、独立池映射方式分别登记为旧入口行为 |
| 2. 实现只读适配 | 两种来源转换为相同内存记录。验收表头空池、前导零、乱序、缺日、错版本、坏哈希、重复 ID、映射失效及越界日期 |
| 3. 实现 F00 | 用第 4 节示例及 499、500、501 只边界测试。全部路由为空也写合法空池。并行完成顺序和 CSV 物理行序变化不得改变结果 |
| 4. 双跑复核 | 九路 2,430 个信号日逐日比对。按旧入口各自顺序和键重放，名单、名次和来源应一致。再对新统一口径报告逐日新增、移除、名次变化，区分映射差异和通路次序差异，不强求三种旧结果同时一致 |
| 5. 防未来与恢复 | 篡改 T+1 以后名单、映射、版本及标签，T 日及以前的证券、顺序、分数和决定不得改变。允许全期池标识改变。移除标签目录仍可生成。模拟写入中断、清单损坏、重复启动，验证无半成品交付 |
| 6. 接入排序 | 排序只凭池清单和自身特征即可运行，关闭原召回根目录访问仍能重放。校验旧模型分数字典不丢来源，排序输出为入选集合子集。旧 rank-pool 按原清单可读，历史记录不回写 |
| 7. 独立实验 | F00 对账后完成八项诊断，再执行容量实验和 F02–F05 同预算对照。逐日核对目标总数等于路由未覆盖、截断损失、保留命中三项之和 |
| 8. 切换与回退 | 先在新运行中显式指定融合清单。通过验收后再切换默认入口，禁止双重截断。回退时选择旧版流水线或上一份已验收的兼容清单，保留新旧证据 |

**首版默认行为** 仍是九路、轮询、500 只。所有新策略和非默认容量都只写独立研究池。此次文档不改变已发布路由、现有流水线或历史产物。
