# 排序一期数据交付契约

**_002 已限定签发，仅供历史全市场预训练。** quant_etl 交付全市场共享特征、全市场训练索引、独立监督和视图定义。Hephaestus-Forge（Hep）按交易日加载，负责时间切分、训练折参数与模型训练。Atropos 按日生成无标签内存视图。字段来源、技术指标与覆盖缺口见[取数地图](ETL_P1.md#取数地图)，监督定义见[样本契约](DATA.md)。

对照版本为 Atropos 1dcea07 工作区设计、quant_etl 3d192bb、Hephaestus-Forge ed22b5e 的 docs/PROJECT_BOUNDARIES.md。以下是排序专用接口，不复用词向量训练器。

## 1. 固定入口和目录

**一期必须交付 2000–2025 全部 26 个年度的一份未切分数据集。** 当前 v2 日汇总范围为 20000104 至 20251231，共 6,301 个交易日。按交易所日历逐日对账，覆盖全市场特征、全市场证券索引和各任务的监督状态。预热历史另计。不得把可用数据的交集作为新的起止日期。

版本根 `manifest.json` 是 Hep 读取全期样本的唯一入口。quant_etl 不预切数据、不拟合跨日训练参数。由 [Hep 切分](TRAINING.md#2-时间切分与-gpu)并把训练、验证、测试日期索引写入本次训练输出。

三个项目各自写入仓库根目录的 `output/`。下表路径均相对于产出方项目根目录。运行目录与模板分开管理。

| 产出方 | 本地路径 | 读取方 |
|---|---|---|
| Atropos | `output/evaluation_datasets/recall_rank_targets/v2/` | quant_etl 仅在监督阶段读取全市场标准标签 |
| Atropos | `output/rank_pipeline/pools/{pool_id}/manifest.json` | Hep 专项及同池比较只读，锁定规则版本、日期、截止时间、每日成员哈希。预训练与 ETL 无需此文件 |
| quant_etl | `output/rank/temp/audits/ranker_inputs/{YYYYMMDD}/{run_id}/audit.json` | 输入对账，不能当作已验收数据集 |
| quant_etl | `output/rank/datasets/{version}/manifest.json` | Hep 只读训练入口 |
| quant_etl | `output/rank/datasets/{version}/features/` 和 `metadata/` | Atropos 历史回测按日投影白名单字段 |
| Hephaestus-Forge | `output/rank/{model_family}/{model_version}/runs/{run_id}/release_manifest.json` | Atropos 按清单定位 Engine |
| Atropos | `output/rank_pipeline/{model_id}/runs/{run_id}/` | [按模型归档](INFERENCE.md#排序输出目录)，rank/ 存预测和回测，evaluations/ 存独立报告 |

Git 只提交程序、契约、配置模板和测试。生成的数据、清单、日志、模型和报告不随仓库分发。首次克隆后由生产方重新生成，或从受信任的交付副本恢复并核验指纹。每个消费方通过本机配置显式指向生产方清单，清单内使用约定根目录下的相对路径。缺失或校验失败即停止，禁止扫描最新版本、向对方目录写入或将训练集复制进推理目录。原始数据源位置保持不变。

本机配置根为 `D:/tool/pycharm_workspace/quant_etl/output/rank/datasets/`。示例版本 `r1_20000104_20251231_001` 仅示意，实际版本由发布清单指定。Hep 配置只需指定训练清单、预期指纹、特征视图和时间折配置。禁止搜索最新目录。训练清单的绝对路径示例为

```text
D:/tool/pycharm_workspace/quant_etl/output/rank/datasets/r1_20000104_20251231_001/manifest.json
```

```text
output/rank/
├── datasets/
│   └── r1_20000104_20251231_002/       # 仅历史全市场预训练
│       ├── manifest.json               # Hep 唯一入口
│       ├── features/YYYYMM/YYYYMMDD/   # rows.csv 和按日 Parquet
│       ├── targets/y003/YYYYMMDD/      # labels.parquet
│       └── metadata/
│           ├── files.jsonl
│           ├── groups.csv
│           ├── supervision.csv
│           ├── schema.json
│           ├── calendar.csv
│           ├── metadata/views/H.json
│           ├── universe/u002/YYYYMMDD/ # securities.csv 和各族 *_ref.npz
│           └── audit/                  # 版本验收证据
└── temp/
    ├── pilots/                         # 小样与检查点
    └── audits/                         # 独立对账
```

正式版本只引用版本内相对路径。每日特征包括 daily、intraday、liquidity、market 和可选 extra 分族，保留 lineage.jsonl 与 missing.csv。训练和历史回测共用按日分片，不另存训练集或逐日推理副本。临时诊断脚本也放在 temp 下。试制包保留原内部布局，不能用于正式训练。

### 全市场训练与每日推理

2000–2025 按 T 日当时在市的全部 A 股建样本，记当日数量为 U。按历史上市、退市和代码变更时点重建，禁止拿今天的名单回填，禁止固定为 500 或 5,000。每个交易日和稳定证券 ID 唯一。保留未召回、后来退市、停牌、ST、预热不足和缺行情的在市行。另列 T 日资格、缺失原因和各任务监督掩码。无资格、未知或未成熟不自动作负例。缺历史证券主表时报告缺口，禁止以有行情或有标签的股票代替全市场。

- 主交付为全市场特征、窗口引用、三期限分类和全市场 v2 榜单监督。先冻结全市场行轴，再按日期与证券 ID 左连接监督。metadata/groups.csv 不依赖召回，未提供任何候选文件也能独立签发和预训练。
- 历史回测由 Atropos 受限适配层按 T 日投影无标签视图，不落盘。quant_etl 不接收召回文件、名单或池版本。视图绑定当日全市场证券表、窗口索引、只读特征分片、字段视图、截至 T 的日历和文件哈希。无需复制特征或等待标签。Atropos 独立按信号日和稳定证券 ID 映射候选，换通路、调预算或重排候选均不重建特征。
- 通用验收要求（_002 限定例外见文末）逐日核对全市场主键与独立 PIT 在市清单双向差集均为空，报告 U、有效监督数、缺失数及推理行数。构造 U=5,200、M=500 的测试日，必须保留 5,200 行和全部 4,700 行未入池样本。删除或替换召回文件后，全市场特征、标签、样本顺序与训练和当日推理指纹必须完全相同。

### 磁盘预算与保留范围

运行前按早中晚年度真实样片估算新增压缩分片、文件系统分配开销、临时写入、检查点、导出和报告的同时在盘峰值。按卷合并并发任务预算，默认预留 max(20 GiB, 卷容量的 5%)。剩余空间不足以覆盖峰值和余量时拒绝启动。每个分区、保存点和导出前复核，低于余量时安全停止，不删除其他任务文件腾空间。只自动回收本次运行拥有、已关闭、可重建且无引用的临时文件。历史产物清理前按清单依赖列出路径、大小和保留理由，确认后执行。

| 项目 | 默认保留 | 不重复保存 |
|---|---|---|
| quant_etl | 共享特征、在市行轴、监督、索引、入口和验收证据 | 每个版本引用未变分片，禁止训练和推理各存一份 |
| Hep | 配置、折索引、曲线、峰值、最佳权重和已验收构建 | 仅训练期间滚动保留最近完整恢复点，临时监控权重按[测试回放规则](TRAINING.md)释放 |
| Atropos | 冻结池、逐股预测、交易记录、评价引用和必要报告 | 映射在内存完成，入口 HTML 仅链接，不复制模型、特征和逐股明细 |

共享特征、证券行轴和窗口索引按不可变分片仅存一次。训练和历史回测引用同一份，禁止按模型、时间折或召回通路复制。标签统一写 labels.parquet（ZSTD），按日按列读取，不再同时落 CSV 和 NPY 标签副本。监督缺失、成熟时间与审计字段必须保留。分片校验通过后即释放本次构建临时缓冲与中间文件。 已发布清单引用的任何工件均不参与自动淘汰。跨版本仅可对哈希一致的不可变文件使用同卷硬链接，清单不得引用其他版本或 temp。

### 数据版本规则

目录 {version} 等于 dataset_version。每次签发冻结完整的 2000–2025 全市场索引、特征引用、监督与审计。池版本只在 Atropos 管理。

| 变化 | 应更新的版本与文件 |
|---|---|
| 只改网络、随机种子、训练折或使用已交付视图中的有序列子集 | 沿用数据集。Hep 冻结列名、顺序、掩码和投影哈希，推理按同一投影加载 |
| 召回名单、通路或预算变化 | Atropos 新建池快照，Hep 重验专项表现并记录池版本。quant_etl 所有版本及文件保持不变 |
| 改目标公式、成熟规则或修订标签 | 新 label_version 和数据集。重建监督及可用时刻，保持无标签输入隔离 |
| 改特征公式、来源或历史修订 | 新 feature_version 和数据集。重算受影响分片及后续滚动、递推依赖。字段类型、单位或语义变化另升 feature_schema_version |
| 新增视图或改变视图定义 | 新数据集，view_sha256 取视图文件原始字节的 SHA-256。已有列只更新映射，缺列须先发布新特征 |

共享分片按文件清单引用版本内不可变路径，复用前核验行轴、来源、时点、语义和文件哈希。发布前按早中晚年度真实样片估算新增分片、索引、临时文件和保留版本的磁盘峰值，空间不足停止。先在同卷临时目录校验全期，再原子重命名到未使用的版本目录。禁止原地修改、覆盖或删除仍被引用的分片。回滚时成套切回旧清单及预期指纹，不拼接不同版本的文件。

- f003、u002、y003 分别表示特征、在市名单、标签的不可变版本。YYYYMM 为交易月，YYYYMMDD 为信号日。预热月也要纳入引用。强制按 YYYYMM/YYYYMMDD 写独立不可变日分片，实际路径由文件清单指定。不得改写旧清单引用的文件。
- 共享数据每个交易日只存一份，模型窗口通过索引取得。新增已生产列的模型对照只改视图。发布前先在临时目录完成验收，原子发布清单。推理进程无权读取完整清单、标签、监督统计或验收报告。实时推理延期。
- 示例仅列出 H 的必需组。可选组以 schema 和文件清单显式列出。不得靠目录存在与否自动改变输入维度。

## 2. 文件编码与清单

JSON、JSONL、CSV 一律 UTF-8 无 BOM。CSV 首行为字段名，逗号分隔，双引号转义，空字段代表缺失，代码、ID 和日期按字符串读。日期 YYYYMMDD，时间 RFC3339 带 +08:00。共享数值特征统一按日分族写 Parquet，压缩算法 ZSTD。四个窗口索引按日按族使用 NumPy .npz（DEFLATE，唯一数组 ref），旧试制包按清单兼容 .npy，不同时写两份。NPZ 按日解压所需索引，不使用 mmap，读取后及时关闭。数组为 C 顺序、小端、无对象和 pickle。特征 float32，布尔掩码 uint8（1 有效、0 缺失），引用 int32，时间 int64 UTC 微秒。有效值必须有限，NPY 缺失特征存 NaN 并配同形掩码，禁止直接送进网络。按特征字典和有效值验证，缺列、错序或缺文件必须失败。

### 共享特征物理布局

- daily、liquidity 和连续 extra 表每行对应 rows.csv 的一个 row_idx。intraday 每个 row_idx 固定 48 行，按 row_idx、bucket_idx（0 至 47）升序，空桶保留。market 每日一行，row_idx=0。所有表含 trade_date、row_idx，个股表另含 security_id。文件名中的特征族决定如何解析引用，禁止依赖扫描返回的行顺序。
- 每个 feature_id 单独一列，物理列名由 schema.json 的 storage_column 唯一指定。值为可空 FLOAT32，用 Parquet 有效位图表达缺失，未缺失值必须有限。读取时按投影列生成同形 uint8 掩码，再按视图顺序组装张量。不得把全部特征打包为一个无法按列读取的数组。日内行组边界按完整证券切分，初始每组 256 只，日线初始每组 1024 只，尾组允许不足。
- files.jsonl 对 Parquet 另记 format、compression、row_count、schema_hash、row_groups（每组的序号、最小和最大 row_idx、解压字节）。dtype 和 shape 记录逻辑特征张量的类型与形状。按行组和列名读取，Hep 按[分批加载与内存回收](TRAINING.md#分批加载与内存回收)限制缓存和预取。禁止将共享表另存为全量 NPY 副本。
- 文件哈希按块流式校验。quant_etl 发布跨月样例及完整列宽下的压缩率、行组大小、解压峰值和读列基准。Hep 和 Atropos 均须验证 Parquet 读取依赖支持 ZSTD，并通过同一固定样例的值、掩码与行序对账。

### 训练入口

manifest.json 必含以下字段。示例中的尖括号在发布时替换，样例故意未签发。

```json
{
  "contract": "atropos.ranker.v2",
  "dataset_version": "r1_20000104_20251231_001",
  "dataset_fingerprint": "<sha256>",
  "source_fingerprints": {"features":"<sha256>","calendar":"<sha256>","universe":"<sha256>","targets":"<sha256>"},
  "universe_fingerprint": "<sha256>",
  "feature_version": "f003",
  "view_sha256": "<sha256>",
  "feature_schema_version": "f003",
  "universe_id": "u002",
  "label_version": "y003",
  "trigger_type": "not_applicable",
  "trigger_threshold_version": "not_applicable",
  "start_date": "20000104",
  "end_date": "20251231",
  "timezone": "Asia/Shanghai",
  "target_order": ["y_1d","y_5d","y_10d","rank_target"],
  "files": "metadata/files.jsonl",
  "files_sha256": "<sha256>",
  "groups": "metadata/groups.csv",
  "schema": "metadata/schema.json",
  "views": {"H":"metadata/views/H.json"},
  "acceptance_status": "draft"
}
```

路径统一使用 /。全部相对数据集版本根。拒绝绝对路径、目录穿越和链接越界。files.jsonl 每行一个文件，按 path 升序，字段为 path、role、bytes、sha256、shard_id、dtype、shape。非数组的 dtype、shape 为 null，非分片的 shard_id 为 null。清单列出所有可读依赖，不含自身和入口。dataset_fingerprint 为去掉自身字段后 manifest 按 UTF-8、键递归升序、无空格、非 ASCII 不转义序列化的 SHA-256。外部实验配置另锁定预期指纹。逐日 universe_fingerprint 按下文证券行轴算法计算。仅 acceptance_status=accepted 且契约、清单、哈希、形状、版本均通过时训练。

历史回测由受限适配层在内存中构建每日视图，记录 contract、signal_date、as_of、universe_id、universe_count、universe_fingerprint、universe_path、feature_version、feature_schema_version、view_sha256、view、files、files_sha256、input_fingerprint、acceptance_status。input_fingerprint 同上述规则排除自身。只允许引用当日在市全量行轴、视图、必要历史特征与索引。禁止挂载训练入口、监督、事后统计或含未来行的整月分片。历史回放若月分片含未来行，quant_etl 提供截至当日的只读切片或按日物理分片。日历也只提供截至 T 的有效前缀。

### 字典与特征视图

历史训练数据独立构建。实时推理原始数据重跑后再单独对账，`live_parity=deferred`。历史回测仅投影 `metadata/calendar.csv` 截至 T 的前缀和 `metadata/views/H.json` 冻结字段。按同日有效输入与训练侧对账。

- schema.json 含 version、groups、features、reason_codes、session_buckets。每列记录 feature_id、family、column_index、dtype、unit、formula_version、source_fields、lookback、initialization、available_at_rule、normalization、missing_policy、train_inference_parity、enabled_from。日内 48 桶逐个写 start、end 和竞价归属。字段示例为 daily.ma20_gap，公式 C/MA20−1，单位 ratio。
- metadata/views/H.json 按组列出 source、feature_ids（有序）、axes、mask、transform、required 和 schema_sha256。维度等于该组 feature_ids 长度。仅由训练前预登记的列白名单决定。禁止按全期覆盖率、未来收益或全样本方差挑列。禁止将 route_ids 或池成员信息列入模型视图。类别字典预先固定或由 Hep 在训练折拟合，未知类别有独立编码。

## 3. Hep 读取的样本与张量

metadata/groups.csv 每个交易日一行，按日期升序。universe_path 和 target_path 的依赖登记在训练 files.jsonl。召回文件与每日推理映射不得纳入训练指纹。universe_fingerprint 对 [日期,universe_id,row_idx,security_id] 按日期与行号计算，按日期和行号升序，将每行紧凑 JSON 数组编码为 UTF-8 并追加 LF，拼接后计算 SHA-256。

全期日索引与日历一致。训练和推理都以当日在市名册为行轴。

```csv
signal_date,as_of,universe_id,universe_count,universe_fingerprint,universe_path,target_path
20251231,2025-12-31T18:00:00+08:00,u002,5200,<sha256>,metadata/universe/u002/20251231,targets/y003/20251231
```

时间与 5,200 行均为示意。as_of 取预先冻结的决策截止，不能根据事后数据到达情况后移。supervision.csv 单独记录 signal_date、task、valid_count、positive_count、unknown_count、not_matured_count，仅供审计。

| 文件 | 表头或内容 | 约束 |
|---|---|---|
| calendar.csv | session_idx,trade_date,as_of | 连续交易日序号，含预热日 |
| rows.csv | row_idx,trade_date,security_id,symbol,feature_as_of | 分片内按日期、稳定 ID 升序，row_idx 从 0 连续。市场数组按分片内日期升序，每日一行，对应日期在文件清单额外提供 dates 数组 |
| securities.csv | row_idx,signal_date,security_id,symbol,as_of,eligible_t,reason | 按稳定 ID 升序，行号从 0 连续。全市场引用及监督同序 |


| lineage.jsonl | trade_date、row_idx、feature_id 或同源列组、source_id、source_hash、event_at、published_at、first_seen_at、effective_at、available_at、revision、dependency_hash | 可按同源批次压缩，必须可定位到单值及其全部依赖。市场行另标 scope=market |
| missing.csv | trade_date,row_idx,feature_id,bucket_idx,reason | 对应无效单元，区分停牌、未上市、预热、缺源和晚到 |

训练与推理共用全市场窗口引用，证券轴为 U。缺行情保留原行和掩码。Atropos 仅投影实际候选对应的行。

令 N 为共享日分片的证券行数，S 为分片交易日数（固定为 1），U 为当日在市证券数。F 为各组实际列数。每个引用的最后两项为 [shard_id,row_idx]，按组和 shard_id 在 files.jsonl 查找唯一数组。索引由 quant_etl 生成。Hep 只做数组读取和切片，不以行号猜测其他日期的股票位置。

| 组 | 共享数组形状 | 当日引用形状 | 取列后送 Hep |
|---|---|---|---|
| 日线 | daily [N,Fd] | daily_ref [U,60,2] | [U,60,Fd选] |
| 日内 | intraday [N,48,Fi] | intraday_ref [U,5,2] | [U,5,48,Fi选]，可顺序展平为 240 步 |
| 流动性与交易制度 | liquidity [N,Fl] | liquidity_ref [U,2] | [U,Fl选] |
| 市场 | market [S,Fm] | market_ref [20,2] | [20,Fm选]，同日共享 |
| 全市场分位 | 从日线分片取当日预计算列 | daily_ref 末行 | [U,Fr选] |


共享表从有效位图生成掩码。日线、日内和市场序列分别对应截至 T 的连续 60、5 和 20 个交易日，升序、包含 T。缺历史的引用为 [-1,-1]，先屏蔽再取值，严禁把 -1 传给 NumPy 读到末行。校验每个有效引用的日期、证券和截止时间。停牌保留原日位置。缺少整份必需分片、重复证券、错日、越界或行轴与当日在市名册不符均拒绝。批处理多个日期时独立增加 batch 轴和 member_mask，注意力、排序配对及损失均隔离日期与填充位。

其他已生产的连续特征族使用 extra/<family>.parquet 与 daily 相同行轴，复用 daily_ref 或其末行。可选变长事件和图在 features/分片/extra/ 下按族交付 records.parquet（事件含 event_id、security_id、available_at、revision、payload_ref，图含 src_id、dst_id、effective_at、available_at、weight），另交当日 universe 目录内该族的 offsets.npy（int64，长度 U+1）和 refs.npy（int32，[K,2]，分片与记录行号）。启用前在视图写明字段、顺序、截断和掩码，缺少时点证据的记录不可连接。

## 4. 独立监督与时间折

targets/y003/YYYYMMDD/labels.parquet 一行对应 securities.csv 一行。固定列为 row_idx、signal_date、security_id、symbol、entry_date、entry_high、label_version、forward_end_date、forward_return_5d、label_status、label_available_at、recall_target、rank_target、rank_target_valid、rank_target_available_at、rank_snapshot_id。各期限 h ∈ {1d,5d,10d} 另列 y_h、exit_date_h、return_h、status_h、valid_h、available_at_h、reason_h，h 替换为实际后缀。五日同义列必须逐行一致。1、5、10 日标签按交易所日历分别在 T+2、T+5、T+10 收盘成熟，完整 v2 榜单按 T+5 收盘成熟。无需标签文件生成时间凭证。未知或未成熟任务屏蔽，Hep 按每折截止时刻再次逐任务屏蔽。

Hep 按列投影生成以下内存数组，顺序均为 1d、5d、10d、rank_target。分类有效性取 valid_h，榜单取 rank_target_valid。不可判定值仅在内存编码为 255。

| 数组 | 类型和形状 | 解释 |
|---|---|---|
| y | uint8 [U,4] | 固定顺序 y_1d、y_5d、y_10d、rank_target。0/1 为已判定，255 为不可判定 |
| y_valid | uint8 [U,4] | 1 表示该标签版本按交易日历已成熟且结果可判定。有效负例保留，未知和未成熟为 0 |
| available_at | int64 [U,4] | 各目标最早可安全使用的 UTC 微秒，未知为 -1。完整榜单取 T+5 收盘 |

T+1 最高价只进入监督。五日直接取共享 v2，十日为 T+10 收盘，一日为 T+2 收盘。三期限契约须匹配 `rank_p1_v1`，版本不符或整榜不完整时不得签发完整四任务训练包。历史修订保留不同目标版本。仅选择当折截止前已可见的版本，不得用最新修订值配旧时间。

Hep 的 Dataset 按日分组，批次 member_count 为当前块的实际行数，返回 x、x_valid、member_mask、y、loss_mask 和仅供追踪的日期与证券 ID。读法如下，函数名表示接口行为，尚未提供实际加载器。

```python
release = verify_release(manifest_path, expected_fingerprint, view="H")
# 全市场按日连续分块，day 表示当前块。
for day in release.iter_batches(fold, split, scope="market", chunk_rows=128):
    if day.member_count == 0:
        continue
    x, x_valid = gather_checked(
        day,
        columns=release.view.feature_ids,
        cache=bounded_cache,
        index_mmap_mode=None,
        allow_pickle=False,
    )
    y, valid, at = read_targets_checked(day)
    mask = (valid == 1) & (at >= 0) & (at < cutoff_us[split])
    safe_y = np.where(mask, y, 0).astype(np.float32)
    yield x, x_valid, np.ones(day.member_count, dtype=bool), safe_y, mask, day.ids
    del x, x_valid, y, valid, at, safe_y, mask
    bounded_cache.evict_expired(day)
```

先按信号日划分训练、验证和测试，再独立套用上述监督掩码。训练截止早于首个验证决策，验证选型锁定早于首个测试决策，测试仅在模型锁定后按评价快照回放。训练用训练截止，验证用选型锁定时刻，测试用评价冻结时刻。无效目标不进入 BCE、配对、类别权重和归一化分母。某日只有五日目标可用时，该日其他任务仍屏蔽，全部成员保留。训练跨日缩放仅拟合训练期可见特征，按有效掩码变换后才填零。任何标签、成熟标志及统计、日期后验信息不得进入模型输入或成员筛选。

## 5. 防未来函数与交付验收

1. 独立构建特征。对序列中每个历史日 d，取该日截止时可知版本。available_at 至少取实际发布、首次到达、生效及全部依赖可用时间中的最晚值，且不晚于 as_of(d)。区分历史可见证据与本次离线计算时间。无可见证据不得以报告期、文件名或后补采集时间推断。晚到数据只能影响可见后的决策。禁止居中滚动、负向移位、反向填充、全期标准化、未来确认点回写、用未来存续或可交易性筛选样本。行业、中性化和截面统计使用该日可见成员。学习型上游预测须有当折留出和权重时点证据。
2. 先冻结当日在市行轴、特征、统计分母、掩码和输入指纹，再在隔离任务中连接监督。未来价格、状态、标签可用性及标签统计不得决定特征、行数、样本顺序或全市场分位。历史探索的候选版本要记录发现区间，不得把回溯复算当作真实前向记录。
3. quant_etl 提供可由 Hep 读取的跨月小样，覆盖至少 60 个交易日及递推预热，含超过 5,000 行的交易日、分块尾批、换码、停牌、未上市、行业缺失、尾部未成熟与晚到修订。另交故意错误的未来引用、-1 尾行、标签混入输入、列错序和指纹不符用例。正常样例比对证券顺序、选列、数组和掩码，非法样例必须拒绝或对合法缺失安全屏蔽。Hep 首次接入须完成一批前向、掩码损失和反向传播，不能读取源行情。
4. 对固定 T 分别截断未来分区、修改未来行情及晚到修订，确认扰动确实生效后重建。T 及之前成员、窗口引用、数值、掩码及当日输入指纹应一致。移除监督权限和打乱未来标签后重复推理，固定引擎下分数在预登记容差内、名次和 Top20 完全相同。故意注入越界数据证明检查会失败。按折扰动锁定后数据，训练样本、预处理、最佳步和选型不得变动。
5. quant_etl 的数据验收只覆盖数据侧。metadata/audit/coverage.csv 逐日逐列列出 date、feature_id、eligible、valid、missing、reason。sources.jsonl 登记 source_id、path、sha256、版本和可用证据。parity.csv 记录 date、feature_id、compared、mask_diff、max_abs_error、tolerance、status。leakage_tests.jsonl 每项写 case、date、before_hash、perturbed_hash、after_hash、first_difference、status。acceptance.json 汇总检查项、失败原因及证据路径。缺证据为 unverified，必需项失败或未验证禁止签发 accepted。Hep 训练折审计、Atropos 推理反事实检查分别在对应项目验收，任何一项未通过均不得宣称全链路无泄漏。

## 九路基线与排序池

现行配置在 N-13 后加入 [N-08 LightGBM](../recall/n08_lightgbm_recall.md) 十特征版 `n08_lightgbm` 1.1.0。九路共同覆盖 2016-01-04 至 2025-12-31，共 2,430 个信号日。全市场预训练仍可使用 2000–2025 数据集按折切分。专项训练和同池排序回测仅在九路共同覆盖且通过验收的日期内进行，最多 500 只选 20 只。

**待交付。** 已发布逐路名单，尚未冻结九路排序池。现有 `rank-pool` 按完整 6,301 日校验所有通路，不能直接生成上述区间的九路池。后续按[召回融合设计](../recall_fusion/README.md)接入独立冻结池。核验逐年 N-08 模型训练截止与预测日期、路由顺序、去重截断规则、每日文件哈希及证券身份对齐，生成新池 ID 和清单。缺路或越界时报告日期和通路，禁止自动降级为八路、补空名单或借用其他年份模型。

## 八路历史池复现

以下仅记录旧八路复现流程。执行前须恢复与原冻结清单指纹一致的八路配置和目录，不能直接使用已切到九路的本地配置。安装项目的 `.[rank]` 依赖，在 Atropos 根目录执行以下命令。示例复核已有池，禁止覆盖同名池。

```powershell
atropos-recall-pipeline rank-pool --config config/recall_pipeline.local.json --rank-build ../quant_etl/output/rank/temp/builds/r1_20000104_20251231_002 --verify-pool
```

quant_etl 的 `ranker-dataset --step reproduce` 负责生成全市场数据。此处只读构建目录中的 `quality/aliases.json`、`review/metadata/calendar.csv` 和 `review/metadata/universe/u002/<日期>/securities.csv`，不读监督标签。根据配置和冻结目录校验原八路文件，先统一证券代码，再按路由轮询去重，最多 500 只。名册仅用于事后对齐，未匹配记录原样保留。

本次池位于 `output/rank_pipeline/pools/published8_20000104_20251231_7af5182d07/`，包含每日 Parquet 和 `manifest.json`。复核时逐日比较内容、顺序、行数及文件哈希。出现未映射股次时命令打印统计并返回非零，研究池不得用于训练。输出目录仅存数据、日志和验收证据，复现不需要其中的脚本。

### 冻结后的身份与标签对账

下列只读命令单独运行，与生成和重放互斥。先检查冻结池、交易日历、全市场名册和分钟审计记录，再按月核对同日 v2 的 `signal_date` 和 `security_id`。不读取未来收益或目标真假作为资格条件，不改变候选排序、特征或监督。

```powershell
atropos-recall-pipeline rank-pool --config config/recall_pipeline.local.json --rank-build ../quant_etl/output/rank/temp/builds/r1_20000104_20251231_002 --audit-targets output/evaluation_datasets/recall_rank_targets/v2
```

输出 JSON 中 `outside_roster` 为分钟行情里有记录但名册无对应行的股次，`unmapped` 为冻结池缺名册股次。仅在后者中区分有无同日 v2 行。无标签表示无法评价，禁止填负例或用未来标签过滤候选。两类缺口任一非零，退出码为 1，未授权训练。命令无需生成新数据副本。

2000–2025 共 6,301 日，八路冻结池 3,063,231 股次。全市场缺名册 4,485 股次，其中 753 股次进入冻结池。两组与同日同 ID 的 v2 交集均为空。该结果只说明按现有主键没有丢失已收录的 v2 行，不能证明历史名册或 v2 本身完整。

| 原代码 | 冻结池缺口 | 首末缺口日 | 修复前必须核实 |
|---|---:|---|---|
| 600018 | 451 | 20000816–20041224 | 旧证券与 20061026 上市主体分别建档，核实旧证券退市及换股边界，禁止继承旧窗口 |
| 300114 | 302 | 20101104–20250113 | 核实与 302132 的换码生效日及重叠行情，复权基准不同，不能静态拼接 |

上游核实后创建新版本，逐日复核在市身份、窗口、交易资格和标签覆盖。当前复核包和八路历史池保持冻结。

## 2000–2025 历史全市场预训练限定验收

quant_etl 项目内入口为 `output/rank/datasets/r1_20000104_20251231_002/manifest.json`，SHA-256 为 `fc2d11e54c16c6b474f52715e4bfd2d7bea32122f976050a876f4a75eaf991cd`。共 6,301 个交易日、16,967,731 行。Hep 仅可按训练折及任务成熟掩码预训练。八路池专项和实时推理均未获准。

只对冻结的 _002 批次接受名册例外。按日期和原证券 ID 记录 600018 的 1,064 股次和 300114 的 3,421 股次，见版本内 `metadata/audit/quarantine.csv`。这些记录原本就在训练行轴外，不填负例、不拼代码、不删除其他日期的合格记录。八路池涉及其中 753 股次，原池保持冻结。五日截断及扰动抽查见 `metadata/audit/replay.json`，不能据此保证全期无泄漏或历史身份完整。
