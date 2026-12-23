# R-06 / R-14-C 财务 PIT 数据源核验

核验范围为 2021–2025 年信号日及计算同比、单季和 TTM 所需的前置报告。

| 来源 | 核验结果与用途 |
| --- | --- |
| 巨潮资讯、交易所官方公告 | 巨潮历史查询样例返回证券代码、公告 ID、公告时间戳、标题和 PDF 路径。以正式报告、补发、更正和重述的公告及全文建立公开时间和版本链。交易所档案可交叉核对、补缺。仍需核验沪深北覆盖和旧版原件可取得性。 |
| 本地通达信 `D:/tool/dataset/source_data/tdx` | `financial_http`、`financial_facts_pit`、`financial_restatements` 提供结构化快照、MD5 和部分字段差异。PIT 快照为 39 期、184,691 行。归档版本清单含 74 个版本、13 个多版本报告期和 23 行差异。FN74 营业收入、FN96 归母净利润、FN206 扣非净利润、FN107 经营活动现金流净额用于与公告原文核对。 |
| Tushare Pro | 公开文档确认 `income`、`cashflow`、`balancesheet` 有公告日期、实际公告日、报表类型和更新标志，`disclosure_date` 有实际披露日期，`anns_d` 有公告全文链接。实际接口请求被服务端 `notice_confirmation_required` 拒绝，尚未取得数据。更新标志与披露计划调整不足以单独确认历史财务版本链。 |
| BaoStock | 按项目现有 ETL 对 73 条公告日期缺失记录发起有界查询，73 条全部返回后，1 条匹配，72 条无匹配报告。唯一匹配为 601868、2020 年年报，公告日 2021-03-20。未匹配记录主要是 2019 年报告期中后来使用的 301、920 代码，不能据当前代码推断历史证券身份或日期。 |
| MiniQMT、easy_tdx、tdxquant | MiniQMT 财务样例为空。easy_tdx 的公告和财报接口及 tdxquant 的通达信归档读取可作为后续入口，本轮未从其取得新的历史报表版本。 |

巨潮抽样以 2021-04-19 深交所年报分类查询返回的 32 条公告为基础。300214 的《2020 年年度报告（更新后）》公告 ID 为 `1209723086`，接口时间戳 `1618823735000`，折算北京时间为 2021-04-19 17:15:35。下载 PDF 2,315,147 字节，SHA-256 为 `cb93f40455bc8a3895926095e5706adb76955cc60d851104acd37453cd6f376b`。初版与该更新版的关联仍待核对。[公告 PDF](https://static.cninfo.com.cn/finalpage/2021-04-19/1209723086.PDF)

接口文档。[利润表](https://tushare.pro/document/2?doc_id=33) · [现金流量表](https://tushare.pro/document/2?doc_id=44) · [资产负债表](https://tushare.pro/document/2?doc_id=36) · [财务指标](https://tushare.pro/document/2?doc_id=79) · [披露日期](https://tushare.pro/document/2?doc_id=162) · [公司公告](https://tushare.pro/document/2?doc_id=176)

## 已执行补数

使用 `D:/tool/pycharm_workspace/Hermes/etl/backfill_tdx_financial_announce_dates.py` 和项目指定 Python 环境查询既有 `quality_report.json` 中 73 条缺失日期。结果写入 `D:/tool/dataset/source_data/baostock/financial_announce_dates/announce_dates.jsonl.gz`，附有 source、status、报告期、证券代码和 provider code。manifest 记录 `matched=1`、`no_matching_report=72`。未覆盖原始 TDX 归档。随后运行 `build_tdx_financial_pit_view.py`，用现有的分区 CSV gzip schema 重建 39 期派生视图。

额外只读核验发现 2021–2025 的 TDX 原始财务归档有 363 个版本分区，其中 354 个包含记录并且 ZIP MD5 与分区名一致。对应结构化 `financial_facts` 有 86 个版本目录，其中 85 个包含物化记录。它们提供了可计算的历史数值版本对照，但 `observed_at` 均是本地归档观测时间，不能代表版本首次公开或历史首次接收。现有 `financial_restatements` 汇总没有覆盖上述全部版本分区，因此正式链路仍须把归档版本与公告原文匹配并补齐可用时间。

当前 PIT manifest 记录 1 条补充和 72 条仍缺日期。公告日补充不等于版本链补齐，也不产生历史本地 `first_seen_at`。BaoStock 未匹配行保持不可用，不以公告猜测、代码映射回填或零值填补。

运行日志位于 `D:/tool/dataset/logs/tdx_financial_facts/announce_date_backfill_20261222.log` 和 `pit_view_announcement_supplement_20261222.log`。

## 002222 单证券端到端核验

按 Eastmoney 现有数据约定，为 002222.SZ 福晶科技归档 601 条逐日公告索引和 39 个报告期的完整财报公告。48 个 PDF 文件对应 39 期，其中 9 期同时有“全文/正文”公告条目。每个条目保留 article ID、原标题、notice_date、display_time、eiTime、source_type、PDF 路径和 SHA-256。条目关系未被擅自解释为修订链。

逐期核对结果：

- TDX 39 期结构化数据的 FN314 公告日期均与公告索引 notice_date 对上。
- TDX 留存的 164 个该证券报告期归档版本中，FN74、FN96、FN206、FN107 在同一报告期内的值均一致。2021–2025 共 85 个版本记录，四项值在留存版本间没有变化。归档观测时间属于当前采集记录，不能证明历史首次接收或每个版本的公开顺序。
- QMT `report_time` 对营收、净利润字段和经营现金流各返回 39 个报告期，逐期都与 TDX 对应字段在 float32 舍入精度内一致。`announce_time` 只返回 26 个营收日期键、26 个净利润日期键和 32 个经营现金流日期键。7 个公告日各对应两个报告期，按日期存值会丢失同日其中一份报告，且部分财务字段还有额外缺键。因此不能用 QMT `announce_time` 单独表示公告版本。按报告期连接公告 ID 和发布日期可以保留 39 期。
- 已用 TDX 39 期累计值完成该证券四项字段的单季拆分，Q1 取 Q1，Q2=H1−Q1，Q3=9M−H1，Q4=FY−9M。每期分拆结果保存在对账行，并保留参与差分的报告期；该证券所有归档版本的四项累计值一致。
- 48 个条目仅 6 个有 `display_time`，48 个有 `eiTime`。现有适配层未证明 `eiTime` 等于交易所首次公开时刻。两者和 `notice_date` 均按原字段保留，历史 first-seen 仍为空。

对账数据完整路径为 `D:/tool/dataset/source_data/eastmoney/financial_announcements/002222/`。`manifest.json` 是索引清单，`report_period_reconciliation.jsonl.gz` 按报告期列出公告条目、TDX MD5 归档值及 QMT `report_time` 对照。日分区沿用 Eastmoney 的 `{trade-date}.jsonl.gz` envelope，PDF 保存在 `documents/{notice-date}/`。本核验解决了 002222 单票按报告期关联和 QMT 日期键丢失问题，没有建立全市场 first_seen 或完整历史修订链。

## 时间、修订与拆分

- `public_at` 记录具体公告版本的官方公开时间及精度。`first_seen_at` 由历史接收日志或其他独立、可追溯的当时观测证明。2026 年回抓落入 `observed_at`。历史接收未知时留空。以官方原文重放历史公开信息须显式标记 `official_publication_replay`，单独审计，待评审确认是否接受为历史可用证据。日期精度不足时从披露日后首个交易日使用。R-06 沿用只消费信号日前披露公告的规则。
- 每版保留证券稳定 ID、报告期、公告 ID、原文 URL、PDF 哈希、公告类型及前序版本引用。结构化数值绑定原文页码和表名、报告范围、币种及单位。按更正正文关联补发或重述，无法判定的关系进入待复核。新版本仅从自己的可用时点生效，同 ID 的内容变化也保存独立快照。
- 对同口径的合并报表累计流量，Q1 直接取值，Q2=H1−Q1，Q3=9M−H1，Q4=FY−9M。用信号时点前可用、会计口径可比的端点，核对发布的单季值。如果缺一端或遇到无法对齐的重述，记录缺失。TTM 流量用最近四个连续有效单季求和。ROE 使用已审计定义及权益端点，或使用已验证且绑定公告版本的指标。资产负债表时点余额、比率和加权 ROE 不作累计差分。

## 无标签验收

1. 按年、报告期、交易所、证券状态统计公告原件和版本链覆盖、72 条仍缺公告日、历史接收时间缺失和冲突。优先核对 TDX 的缺公告日期及已知归档差异。
2. 从 2021 年首个信号日向前回溯，覆盖 R-06 的连续季度同比和差分端点，以及 R14-C 的四季连续流量及 ROE 所需权益。按字段比较报告原文、单季差分和结构化接口值，统计可计算证券日和拒绝原因。
3. 复算同一更正事件在生效前后选到的输入版本。补入现有数据目录时沿用各源分区、压缩格式、字段和 schema，原件和版本证据索引单独保留，未经字段映射验证的数据不得写入既有目录。

R-06 和 R14-C 继续标为数据阻塞，等待全区间原始版与更正版配对、时间证据、累计口径和可计算覆盖核验。未导入源数据、生成候选、读取标签或运行回测。
