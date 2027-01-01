# Configuration contract

## 多路召回融合配置（历史回放）

当前单路召回最多 150 只，多路去重合并最多 800 只，融合输出最多 500 只，排序暂定最多选出 100 只。

| 配置项 | 生效范围 | 独立融合接入后的职责 |
|---|---|---|
| `candidate_per_factor` | 每路每日 | 限制上游名单，融合不得改写 |
| `max_merged_candidates` | 每日去重合并 | 默认 800 只 |
| `recall_fusion_release.json` 的 `budget` | F334 输出 | 最多 500 只，交给排序层 |
| `top_n` | 每日排序结果 | 由排序层执行，不影响入池名单 |

[第一轮配置](../config/recall_fusion.example.json)、[第二轮配置](../config/recall_fusion_round2.json)、[第三轮配置](../config/recall_fusion_round3.json)与[第四轮配置](../config/recall_fusion_round4.json) 同时登记预算、方法和检验族。使用[批次清单](recall_fusion/README.md)完成复核与评价。生产排序尚未开放 --fusion-manifest。研究用全并集通过 F01 单独声明，禁止将现有上限设为 0 或 null 来模拟。

## Existing configuration and Stage 2 design

For the [Stage 2 design](ranker/DELIVERY.md), configure explicit local paths to the dated inference manifest and the model release manifest. Resolve output relative to the owning repository root. Never infer a version from directory order. These are design requirements, not existing CLI options.

Atropos runs are controlled by JSON files in `config/`. The JSON file is the
source of truth for a run; Python code should not contain a second hidden set
of paths or trading parameters.

## Loading and path resolution

```powershell
.\.venv\Scripts\python.exe -m backtest --config config\model_backtest.json --validate-only
.\.venv\Scripts\python.exe -m backtest --config config\model_backtest.json --output output\end_to_end_backtests\my_run
```

`BacktestConfig.from_json()` resolves relative path fields against the
directory containing the JSON file. Absolute paths remain unchanged. The
resolved fields are:

- `data_root`
- `sector_data_path`
- `corporate_actions_path`
- `data_quality_exclusions_path`
- `predictions_csv`
- `output_dir`
- `checkpoint_path`
- `resume_checkpoint_path`

This keeps a run independent of the shell's current directory. A configuration
may reference a large external dataset or prediction export, but the path must
be explicit and the input must be validated before a full run. Producer-owned
market data and predictions may stay at their external source. If a local copy,
snapshot, or intermediate data file is needed inside the project, put it under
the Git-ignored `output/` directory. Keep `src/`, `tests/`, `archive/`, and
documentation directories free of data files. `config/` is reserved for run
configuration files.

## Configuration groups

| Group | Main fields | Owner |
|---|---|---|
| Date and capital | `start_date`, `end_date`, `initial_cash`, `benchmark` | application/config |
| Market data | `data_root`, `price_adjustment`, `volume_unit`, exclusions | data adapter |
| Prediction timing | `predictions_csv`, `prediction_timing_mode`, missing policy | prediction source and engine |
| Strategy | `strategy.type`, `top_k`, threshold, weighting, rebalance frequency | strategy factory |
| Execution | fill model, lot size, T+1, participation, pending sessions | broker/fill model |
| Costs | commission, stamp tax, transfer fee, slippage | execution |
| Portfolio and risk | position, sector, leverage, drawdown limits | portfolio/risk |
| Output and recovery | output, reports, plots, checkpoints | application/engine |

## Timing contract

Use one of the supported modes:

- `after_close`: the prediction is available after the session close and can
  drive the next eligible session.
- `before_open`: the prediction is available before the session opens.
- `legacy_previous_session`: compatibility mode for historical exports whose
  timing metadata is not fully audited.

Non legacy modes require timing metadata in the prediction source. Do not solve
a missing timing contract by changing the mode after loading a source.

## Strategy block

The standard model strategy is configured under `strategy`:

```json
{
  "strategy": {
    "type": "ModelBasedStrategy",
    "top_k": 50,
    "min_score": 50.0,
    "rebalance_frequency": "daily",
    "weighting": "equal",
    "score_column": "composite_score"
  }
}
```

The application factory translates this declarative block into a strategy and
injects the configured market data source. Do not instantiate a second copy of
the broker or portfolio in a model runner.

## Validation and reproducibility

`BacktestConfig.validate()` checks date order, numeric ranges, timing mode,
missing prediction policy, execution limits, and strategy parameters. The
engine records a configuration fingerprint in run metadata and checkpoints.

Use a separate output directory for each meaningful experiment. Supported
standalone full-strategy backtest reports default to
`output/end_to_end_backtests/`. Factor research outputs use
`output/recall_pipeline/<pipeline>/<run>/recall|rank|portfolio/`, so each phase's
  backtest artifacts stay with that phase. Keep prediction inputs at their
  external producer-owned location, or store a local copy under `output/`, and
  reference them through `predictions_csv`.
Historical reports from older workflows are archived in
`output/archive/historical_results/`.

## Recall, ranking, and portfolio pipeline

The pipeline configuration uses the standard backtest fields at
the JSON root and pipeline fields under `recall_pipeline`. Start from
`config/recall_pipeline.example.json`. Its output root defaults to
`output/recall_pipeline/`, resolved relative to the JSON file.

Run each phase independently with `.venv\Scripts\python.exe -m backtest.run_recall|run_rank|run_portfolio
--config <path>`. Phase artifacts carry config, data, code, and upstream
fingerprints. Use `--force` to rebuild an existing stage after confirming the
current configuration and local inputs.

## Recall pipeline configuration

各阶段用独立布尔字段登记发布状态。上游发布不自动发布下游，也不切换生产执行路径。

| 阶段 | 配置位置 | 当前值 |
|---|---|---|
| 召回 | [召回配置](../config/recall_pipeline.example.json) 的 `recall_pipeline.factors[].recall_published` | 十路 true，四路 false |
| 召回融合 | [融合配置](../config/recall_fusion_release.json) 的 `recall_fusion_published` | F334 为 true |
| 粗排 | `recall_pipeline.rough_rank_published` | false |
| 精排 | `recall_pipeline.fine_rank_published` | false |
| 仓位管理 | `recall_pipeline.position_published` | false |

后三项仅登记状态。召回读取时兼容旧版 `status`，两种写法冲突时拒绝加载。历史目录、清单和 CSV 继续沿用原来的状态列。融合导出只接受明确的 `recall_fusion_published: true`，不能用上游范围 `scope` 或通用 `status` 授权。

召回策略脚本放在 `src/recall/`，文件名必须以 `recall_` 开头，例如 `recall_momentum.py`。配置中的 `script` 使用不带 `.py` 的完整模块名，如 `recall_momentum`。脚本导出 `create_factor(params, name)`，返回 `recall.Factor` 实例。共享基础模块不属于召回策略，不需要这个前缀。

```json
{
  "script": "recall_momentum",
  "name": "momentum_20_skip_1",
  "params": {"days": 20, "skip_recent": 1},
  "recall_published": false
}
```

因子脚本通过收盘后信号日限制的数据源计算，脚本不得直接读取信号日之后的行情。多个配置因子按 `factor_workers` 并行执行，每个因子只写自己的日持仓目录，汇总结果保持配置顺序。

因子研究配置仍然使用同一份 JSON。标准回测字段放在根节点，研究字段放在
`recall_pipeline` 节点。建议先复制示例：

```powershell
Copy-Item config\recall_pipeline.example.json config\recall_pipeline.local.json
```

研究命令当前读取每只股票一个日线 CSV 文件。文件至少包含：

```text
date,open,high,low,close,volume,amount,adj_factor
```

`data_root` 指向 CSV 目录。`price_adjustment` 和 `volume_unit` 必须与源文件定义一致。
按交易日保存的 PIT JSON Lines 数据需要独立适配和验证，不能直接作为当前 CLI 的
`data_root`。

| 字段 | 作用 |
| --- | --- |
| `pipeline_id` | 运行输出的逻辑目录名 |
| `output_root` | 三阶段输出根目录，默认 `output/recall_pipeline` |
| `factors` | 因子类型、名称和参数 |
| `factor_workers` | 阶段一并行计算因子的最大线程数，默认 `4`，设为 `1` 时串行执行 |
| `factors[].recall_published` | 每路独立发布，缺省且无旧状态时为 false |
| `factors[].version` | 正式因子的不可变发布版本 |
| `factors[].release` | 正式因子的发布日期、审核人和证据记录 |
| `forward_horizons` | 阶段一评价使用的未来交易期数量 |
| `factor_quantile` | 高分组和低分组的横截面比例 |
| `neutralization` | 阶段一横截面中性化方式：`none`、`market_cap`、`industry`、`market_cap_and_industry` |
| `minimum_cross_section` | 计算 IC 和分组收益所需的最小股票数 |
| `minimum_listing_sessions` | 新股进入因子股票池前需要的上市交易日数 |
| `candidate_per_factor` | 每个因子每日最多写出的候选数量 |
| `max_merged_candidates` | 1 至 800 的整数，默认为 800。限制融合前的去重候选数，不足时不补齐 |
| `top_n` | 阶段二评分后最多选出的股票数，默认 100，显式配置优先 |
| `maximum_position_weight` | 阶段三单只股票仓位上限，也受根节点风险限制影响 |
| `target_invested_weight` | 阶段三目标股票投资比例，剩余为现金 |
| `selection_model` | 阶段二选择模型类型和版本 |
| `allocation_model` | 阶段三仓位模型类型、版本和参数 |
| `selection_factor_scope` | 阶段二使用 `published`、`exploratory` 或 `all` 因子，默认 `published` |
| `external_inputs` | 需要计入数据指纹的额外输入文件 |
| `exact_duplicate_tolerance` | 判定因子分数完全重复的数值容差 |
| `high_correlation_threshold` | 判定因子排名高度相关的阈值 |
| `warmup_calendar_days` | 因子面板额外加载的历史日历天数 |

阶段一的信号时间固定为收盘后。正式因子和探索因子都会参与阶段一评价和单因子回测。正式因子必须有版本号及包含 `released_at`、`approved_by`、`evidence` 的 `release` 对象。没有状态字段的旧配置默认按探索因子处理。阶段二默认只消费正式因子，只有显式设置 `selection_factor_scope` 后才使用探索因子。

可选 `point_in_time_fundamentals_path` 指向按生效交易日保存的 PIT 基本面 CSV 分区目录。字段格式见回测数据使用手册。历史 PE TTM、PB MRQ 和市值引用快照可通过 `historical_reference_path` 配置，信号只读取上一个交易日的估值分区。两个数据源 manifest 应列在 `recall_pipeline.external_inputs` 中，纳入输入指纹。

每个阶段完成回测后都会自动生成网页报告，无需 JSON 配置项。阶段一报告按因子版本归档，阶段二和阶段三报告按模型版本归档。报告作为阶段产物记录在 `manifest.json` 中，包含策略和沪深300的区间收益、年化收益、最大回撤、年化波动及 Sharpe。

`forward_horizons` 生成的未来收益只用于 IC、RankIC、分组收益和多空诊断。它们不会成为阶段二和阶段三的输入，也不能被当作每日组合收益进行复利。正式发布时，评审人应检查跨期、样本外、成本后回测、冗余及数据可用时间。程序记录证据，但不使用一条固定收益门槛自动批准发布。

阶段二默认使用 `equal_weight_factor_ranker`，对同一股票获得的因子分数求等权平均。阶段三默认使用 `score_softmax`，按分数分配目标仓位并保留现金。替换模型时，模型配置必须包含稳定的类型和版本，外部模型文件应通过 `external_inputs` 或其他明确输入记录到数据指纹中。

## 研究阶段的路径和复现

一次运行的目录结构如下：

```text
output/recall_pipeline/<pipeline_id>/<run_id>/
  cache/market_panel.npy
  recall/...
  rank/...
  portfolio/...
  run_manifest.json
```

All generated run artifacts stay under this `output/` run directory. The CLI keeps the `stage1`, `stage2`, and `stage3` command names, while output folders use their business names.

阶段一强制刷新会删除该运行下的阶段二和阶段三，阶段二强制刷新会删除阶段三。每个阶段的
`manifest.json` 保存配置指纹、行情输入指纹、代码指纹、上游阶段指纹和输出文件 SHA-256。
缓存是可删除的中间产物，删除后会从输入行情重建。

运行根目录的 `run_manifest.json` 汇总三阶段配置、输入文件 SHA-256、因子和模型参数、代码
fingerprint、可获取时的 Git commit 及各阶段 manifest SHA-256。仓库根目录 `/output/` 已由
`.gitignore` 排除。该规则不会自动取消以前提交过文件的跟踪状态。

## 研究时间边界

自定义因子通过信号日期限制的数据源访问行情和元数据。读取信号日之后的日期会抛出错误。
内置因子直接在截至信号日的行情面板上计算。回测订单由统一引擎交给后续交易日的成交模型处理。
这套代码约束无法替外部行情文件证明复权值、基本面、历史股票池或公司行为记录在当时已经发布，正式回测前应保存数据说明和输入文件校验和。
