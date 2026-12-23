# CFQuant MiniQMT 阻塞数据能力核验

**核验日期：** 2026-12-22  
**Atropos 分支：** `research/cfquant-pit-data-audit`  
**范围：** 对现有 CFQuant MiniQMT 只读查询能力及少量单证券接口样例做验证。未生成召回候选、未读取 `recall_target/v2`、未运行标签回测。

## 结论

MiniQMT 当前可返回部分行情接口，并能下载一个证券、一个交易日的日线样例。它没有解除一期数据阻塞项。当前行业/题材成员接口只支持当前成员；财报字段样例没有返回非空值；历史 ST 下载 callable 不存在；Level-2 历史订单查询在 CFQuant 响应转换阶段失败。MiniQMT 也没有覆盖新闻原文、龙虎榜披露及完整历史题材热度宇宙的接口。

因此不能把 MiniQMT 当前接口可调用等同于 PIT 历史输入完整。没有数据写入 Atropos 数据目录，也没有对已有 PIT 分钟、财报、证券状态、行业、题材或新闻文件做转换或覆盖。

## 小范围接口核验

通过 CFQuant SDK 连接本机 MiniQMT 桥接服务。服务健康端点显示 `starting` 且 `ready=false`，但只读 SDK 请求仍能返回证券资料、行业目录并执行单条行情下载。API 健康状态和单接口响应不能证明完整历史数据覆盖。

| 接口样例 | 结果 | 可得出的结论 |
|---|---|---|
| `get_instrument_detail("000001.SZ")` | 返回 30 个当前证券资料字段 | 可读当前证券资料，不能据此重建完整历史证券状态链 |
| `get_sector_list()` | 返回 2,790 个当前目录名称 | 有当前行业/概念目录 |
| `get_stock_list_in_sector("沪深A股")` | 返回 5,225 个证券代码 | 可读当前成员列表 |
| `get_stock_list_in_sector(name, real_timetag=20210104)` | 当前桥接对应的 QMT callable 只接受一个字符串参数，传入历史时点参数报参数不匹配 | 当前接口不能按历史日期读取成员关系 |
| 单股日线下载及读取，`000001.SZ`、2021-01-04 | `download_history_data` 返回成功；读取返回 `open/high/low/close/volume/amount`，DataFrame 以证券代码为行、交易日为列 | 单证券日线历史查询可用，需单独审计全市场覆盖和导出契约 |
| 单股日线下载及读取，`000001.SZ`、2026-12-18 | 下载后返回同一字段结构及一条收盘价记录 | 仅验证当日样例，不代表历史区间覆盖 |
| 单股分钟下载及读取，`000001.SZ`、2021-01-04 | 下载调用返回成功，但读取为 0×0 空 DataFrame | 当前分钟历史样例未证明可用，下载返回值不能当作数据覆盖成功 |
| 财务查询 `ASHAREINCOME.net_profit_excl_min_int_inc`，`000001.SZ`、2017-01-01 至 2026-12-22、`report_type=announce_time` | 返回 DataFrame 形状为 2,421×1，测试字段非空观测为 0 | 该样例没有可用财报记录 |
| `download_his_st_data()` | QMT 运行时缺少 `download_his_st_data` / `down_his_st_data` callable | 当前环境不能通过该 MiniQMT 下载入口补历史 ST 数据 |
| `get_his_st_data("600518.SH")` | 返回空字典 | 未取得该证券历史 ST 状态记录 |
| `get_l2_order` 单证券、单日期查询 | QMT callable 响应无法转换为 Python 类型，CFQuant 请求失败 | 当前链路没有返回可审计的历史订单簿结果 |

测试中的日线下载写入了 MiniQMT 自身缓存。没有把该缓存数据复制到 `D:\tool\dataset`，也没有把 MiniQMT DataFrame 直接写入现有 JSON/CSV/JSONL 目录。MiniQMT 日线返回布局不同于 Atropos 项目的逐交易日 PIT 文件，任何后续导入都必须先定义经过验证的字段映射、证券映射、时区/交易日和快照 manifest，不得原样拼接。

## 一期数据阻塞项

| 需求 | MiniQMT 结论 | 状态 |
|---|---|---|
| R-04 流动性真空 | Level-2 API 有入口，但当前历史订单查询无法通过桥接返回可用记录，未验证完整历史盘口覆盖 | 数据阻塞维持 |
| R-05 板块资金扩散 | 当前行业目录和成员可读，历史日期参数不被当前 QMT callable 接受，无法重放历史成员关系 | 数据阻塞维持 |
| R-06 业绩预期修复 | 财务读取 API 存在，但测试字段样例为空。CFQuant 文档说明财报需先在 QMT 客户端管理下载，且当前不能证明公告版本链、修订链和首次可用时间 | 数据阻塞维持 |
| R-08 摘帽后重估 | 历史 ST 查询返回空，历史 ST 下载 callable 缺失，无法建立状态连续时间线 | 数据阻塞维持 |
| R-09 龙头题材扩散 | 当前概念成员可读，MiniQMT 当前成员接口不支持历史时点查询；不能重建 2021–2025 题材成员和事件时点 | 数据阻塞维持 |
| R-12 新闻事件与关注度变化 | 当前暴露的 MiniQMT API 未提供新闻原文、证券映射、首次发布时间和修订链查询 | 数据阻塞维持 |
| R-13 题材热度轮动 | 当前概念目录不能证明完整历史题材宇宙、未上榜零值、热度首次可见和历史成员有效期 | 数据阻塞维持 |
| R-15 龙虎榜、竞价与异动 | 当前 MiniQMT 探测没有取得龙虎榜/异动披露及其披露时点的接口或历史样例；不能以普通行情字段代替事件披露 | 数据阻塞维持 |

上述判断只针对本次核验的 CFQuant MiniQMT 接口和现有本地来源。它不表示其他供应商永远无法提供这些数据，也不把数据缺失解释为策略效果失败。

## 保持现有数据契约

现有 Atropos PIT 分钟行情位于 `D:\tool\dataset\source_data\quant_data\point-in-time\YYYY\hs_quant_base_YYYYMMDD.json`。其他专门数据使用各自目录和 manifest，例如 `a_share_metadata`、`kpl_data`、`source_data\news_data` 及 `source_data\tdx\financial_facts_pit`。MiniQMT 的接口返回值没有直接写入这些目录。

若后续使用 MiniQMT 补数，必须先逐字段比对现有目录的 schema、代码类型、时间含义、单位、复权基准、缺失值和版本指纹。只有可映射到既有契约且能保留来源与采集时间的记录才可进入对应目录。当前探测没有达到这个写入条件。

