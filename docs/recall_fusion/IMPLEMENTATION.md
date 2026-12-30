# 融合层工程契约与验收

[详细设计](README.md)定义路径、文件字段及阶段职责。[实验计划](EXPERIMENTS.md)定义算法和统计。首轮历史版以[运行说明](README.md)为准。下表为目标接口与生产验收项，暂未实现的部分包括正式 PIT 交付、联合 Stage 1 输入和默认排序切换。已完成的历史回放及各版本结论见[融合策略实测与经验](README.md#融合策略实测与经验)。每轮验收时按[归档要求](EXPERIMENTS.md)核对文档实测值与报告，保留负结果。

## 1. 拆分开发单元

| 顺序 | 改动位置 | 完成条件 |
|---|---|---|
| M1 | src/recall_fusion/contracts.py、catalog.py、policies.py、pipeline.py，扩展 [CLI](../../src/backtest/recall_pipeline/cli.py) | 只读目录清单，用一个交易日完成 F00 生成、验收、重复执行。再覆盖九路历史 |
| M2 | [原轮询](../../src/recall/combine.py)、[联合流程](../../src/backtest/recall_pipeline/pipeline.py)、[独立池](../../src/backtest/rank_output.py) | 旧入口保留原有语义，新入口显式绑定融合清单，排序不再自行截断 |
| M3 | diagnostics.py、evaluation.py、F01 | 无标签检查和隔离标签诊断各生成完整报告，输出容量曲线。F01 先作为融合层独立对照 |
| M4 | policies.py、历史权重构建入口、tests/recall_fusion/ | F02–F05 分池冻结，同日对比。同一实验计划只生成一次最终汇总 |
| M5 | 排序适配、文档和默认配置 | 固定排序模型验收可变容量，完成回退演练。切换须另行批准 |

所有业务逻辑归属 src/recall_fusion/。原 CLI 只解析参数与调度。首版不创建第十路，不改九路名单，不将融合结果登记为召回源。发布新接口前同步更新 AGENTS.md、架构、配置、开发检查路径、排序交付说明及变更日志。

## 2. 代码边界与调用顺序

```python
load_spec(config_path) -> FusionSpec
resolve_inputs(spec) -> InputSnapshot
read_day(snapshot, signal_date) -> DayInput
fuse_day(day_input, policy, budget, artifact=None) -> DayResult
build_pool(spec, resume_run_id=None) -> Path
verify_pool(manifest_path, spec, replay=False) -> Verification
load_for_rank(manifest_path, signal_date, rank_contract) -> RankInput
```

- FusionSpec 冻结主文档配置、route_order、版本、输出根和预算。来源限定 baseline_catalog 或 stage1，后者要求 stage1_manifest。模式限定 historical_replay 或 production。缺字段、重复键、未知算法及不支持的参数直接失败。相对路径以声明该路径的文件所在目录为基准，不能随调用工作目录改变。
- InputSnapshot 记录完整输入文件索引和哈希。日历决定请求区间内全部交易日，按日期升序处理。调用[已有基线校验](../../src/backtest/recall_pipeline/baseline_catalog.py)后再逐日与日历比对，防止所有通路同时缺一天。读取 catalog.json 中声明的相对路径，逐路核对 route_manifest.json 的 files[YYYYMMDD.csv]、signal_days、route_version、status 及已声明的模型指纹。读取后对同一份字节验签并解析，防止校验与计算使用不同版本。
- DayInput 只含当日 signal_date、as_of、路由顺序、来源记录和已解析的日内有效映射。原始分数统一为 float64。route_index 从 0 开始，rank 从 1 开始。生产策略函数不接收日历全集、其他交易日、评估器、文件路径或可访问未来行的对象。
- DayResult 包含完整 evidence、union、candidates 和 audit。候选的 routes 与 route_ranks 来自该 ID 全部 evidence，按 route_index 升序。support_count 为不同路由数。union 按 fusion_rank 排序，selected 当且仅当名次不超过当日容量。无预算限制时全部保留。禁止将 NaN 当作空值。字段类型见[文件契约](README.md#33-文件契约-v1)。
- build_pool 返回已完成的 manifest.json 路径。verify_pool 默认离线核对产物哈希、行数、键和不变量，replay=True 时再从源重算逐日比对。load_for_rank 仅需融合清单、指定日候选、必要的证据文件及排序自身输入，无权重建源池。

## 3. 时间与标识适配

下列为 Atropos 读取器的内部视图，外部数据仍按原目录和 schema 保存。现有只读输入由适配器转换，缺少等价字段必须报告。不得在本项目补造供应商时间或更改 quant_etl 文件。

| 视图 | 必要信息 | 判定 |
|---|---|---|
| 日历 | trade_date、as_of、日历版本 | 使用事先冻结的中国时区截止。无交易日、重复日或顺序异常停止。不得由某一路的文件名推断交易日 |
| 映射 | symbol、security_id、canonical_symbol、effective_from、effective_to、available_at、版本指纹 | 截止 T 可见记录中选择生效区间包含 T 的最新可见版本，左闭右开。无结束日表示持续有效。同一时点冲突即失败 |
| 路由交付 | 日期、文件哈希、可用时间、模型或公式版本、上游指纹 | 生产要求输入及其所有依赖的可用时间不晚于 as_of。晚到只可生成新版本，不回写历史池 |
| 旧回放 | 当时使用的别名表或原始代码、历史配置顺序、模拟截止 | 仅用于复现。标记 identity_mode=legacy_alias 或 raw_symbol、pit_verified=false；禁止晋升生产 |

正式 identity_mode 为 pit_security_id。新研究没有完整时间证据时允许显式 legacy_alias 回放，单列结果。旧排序池的 18 点模拟时间只用于旧口径对账。使用学习模型的历史路由还需逐折验证训练结束、标签成熟和模型生效时间。交付日与信号日不能混为一谈。

## 4. 运行身份及失败处理

配置扩展项为 identity_mode、policy_params、artifact_manifest、stage1_manifest、experiment_plan。缺省分别为 pit_security_id、空对象、null、null、null。新配置明确指定模式。正式预算来自原配置，冲突报错。经 experiment_plan 登记的研究预算可覆盖原值，仅 historical_replay 生效，记录原值及覆盖值。研究整型预算范围为 1 到所有通路声明上限之和，union_all 必须用 null。禁止 bool、0、负数及小数。CLI 见[主文档](README.md)。

| 文件 | 必填信息 |
|---|---|
| 输入锁 inputs.json | schema_version、mode、identity_mode、period、days、ordered_routes、各路版本及逐日 CSV 哈希、映射与日历版本、代码版本、算法参数、历史权重指纹、预算 |
| 每日 audit.json | date、as_of、generated_at、day_input_sha256、pit_verified、raw_rows、unique_count、sent、cut、empty_routes、route_counts、三份 Parquet 的相对路径、行数与 sha256 |
| 池 manifest.json | schema_version=1、status=complete、pool_id、identity_sha256、inputs_sha256、mode、policy、policy_version、budget、period、ordered_routes、pit_verified、expected_days、completed_days、按日索引的 audit 哈希与文件哈希、全部异常计数 |

inputs.json 位于池根。生成身份时只取逻辑配置、内容指纹和版本，规范 JSON 使用 UTF-8、键排序、紧凑分隔符、禁止 NaN，排除自身指纹、物理路径、生成时间及运行 ID。完整日期范围影响 pool_id。day_input_sha256 只覆盖当日可见输入、有效参数与当日制品，排除全期摘要、未来日和 pool_id。文件哈希按原始字节计算。未来扰动对账比较业务列和 day_input_sha256，排除池 ID、生成时间及其派生文件哈希。

同一身份单写者，使用独占创建的锁记录进程、启动时间、run_id。冲突立即退出。异常写 staging/<run_id>/errors.json，字段为 code、date、route、path、expected、actual。正常退出释放本次锁，残留锁须核实进程已退出再处理。仅允许同卷目录原子改名。禁止输出到仓库外、上游目录或穿过重定向目录。禁止清空目标目录重试。

| 退出码 | 场景 |
|---|---|
| 0 | 完成交付，或同身份产物复核成功 |
| 2 | 参数、阶段或预算不兼容 |
| 3 | 日期、路由、映射、版本或可用时间不合格 |
| 4 | 内容损坏、身份冲突或重放不一致 |
| 5 | 锁冲突、写盘或资源失败 |

## 5. 排序接入与迁移

1. 保留旧版 rank-pool 的全历史校验，不将其 6,301 日假设复制给新入口。显式指定 --fusion-manifest 后，排序按请求区间核对融合清单，日期必须完整覆盖。旧池参数、重建召回选项与新入口互斥。未指定时迁移期仍走旧流程，并在日志标明 legacy。
2. 新的联合 run_all 先等待全部指定路由完成，依次调用 build_pool、verify_pool、run_rank、run_portfolio。融合失败不得调用后两者。独立 rank 模式须绕开 Stage 1 存在性检查和重建分支，保留排序模型自身数据要求。任何上游重跑不得删除旧融合池。
3. 排序声明支持的 ID 类型、最大有效候选数、是否支持动态长度、是否需要原始分数，以及空池行为。超过模型容量时失败。支持填充的模型仅按既定掩码填充，填充行不得输出。空池写空排名，不延用昨日结果。输出 security_id 唯一且属于当日入选集。
4. 标准模式使用冻结顺序。分别保留旧评价登记顺序、联合流程名称排序和历史排序池来源数组排序的回放测试。先以原口径验证一致，再归因映射、次序和预算差异，逐日写出 added_ids、removed_ids、rank_changed、reason。新口径不回写旧清单。

## 6. 必须自动化的验收用例

| ID | 输入或操作 | 期望 |
|---|---|---|
| T01 | 主文档三路样例，B=4 | 8 条来源、6 个 ID、4 个入选。甲保留 A1/B1，乙保留 A2/C2。调换 CSV 行序结果相同 |
| T02 | 同一例 B=3，交换 B 和 C 的配置顺序 | 两次都选择甲、己、乙。再把 B 放到 A 前，第三名变为丁，证明按配置破同轮并列 |
| T03 | 499、500、501 个唯一 ID，预算 500 | 截断 0、0、1。全空池输出三份带 schema 的空表 |
| T04 | 表头空文件、零字节、重复 rank、同路 ID 冲突、错误哈希、少一整日 | 仅第一种通过，其余逐项失败并定位 |
| T05 | 未来日期名单、晚到映射及未来标签分别改写 | 先确认扰动命中测试数据；T 及以前的业务列和日指纹不变。撤销标签目录读取权限仍能生成 |
| T06 | 中断后恢复、同名不同哈希、并行写同池、模拟磁盘不足 | 不交付半成品，不覆盖已完成池，恢复重放一致 |
| T07 | 隐藏召回目录后独立排序，输入超长或伪造未入选 ID | 正常池可排序，越界失败；保留所有入选通路原始分数 |
| T08 | 指定九路请求 2015 年、指定八路请求相同区间 | 前者报告缺 N-08；后者独立验收，不自动降级 |
| T09 | 旧版同口径全期复现 | 2,430 日，21,870 份路由文件。2021–2025 评价 1,207 个成熟日，按原始逐日明细复核，不以四舍五入均值替代 |
| T10 | 从仓库外执行、传入路径穿越或链接、输入 manifest 被篡改 | 外部工作目录不影响正常路径，非法路径与篡改均拒绝 |

单测用临时目录，不依赖本地 2,430 日真实数据。全历史另跑集成验收，输出与 Git 分离。开发提交至少执行 pytest、compileall、Ruff 格式与静态检查，显式覆盖 src/recall_fusion 和 tests/recall_fusion，并核对 CLI 帮助。
