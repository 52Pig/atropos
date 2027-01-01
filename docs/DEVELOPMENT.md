# Development guide

For [candidate fusion](recall_fusion/IMPLEMENTATION.md), implement the read-only F00 replay first. Use temporary fixtures for unit tests, then compare the original daily lists and the replay under the same route order and identity mapping. Keep the full historical replay outside CI. Include `src/recall_fusion` and `tests/recall_fusion` in Ruff and pytest coverage. Run the [fusion experiments](recall_fusion/EXPERIMENTS.md) only on verified, frozen pools.

For [Stage 2](ranker/DELIVERY.md), test path resolution from outside the repository root. Use temporary output fixtures and check that missing or mismatched producer manifests halt the consumer. Keep generated datasets and model files out of commits.

## Environment

Use Python 3.9 or newer. Keep the local environment in the Git-ignored
`.venv/` directory, then install the complete project toolchain:

```powershell
python -m venv .venv
New-Item -ItemType Directory -Force output\build | Out-Null
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev,reports,research]"
```

The `dev` extra includes the test runner, Ruff, and pre-commit. Install only
`.[test]` when you need the smaller test-only environment.

For report plots, add `.[reports]`; factor research can use `.[research]`. All changes follow [project boundaries](PROJECT_BOUNDARIES.md). quant_etl produces samples and features, Hephaestus-Forge trains and exports models, and Atropos owns inference and backtesting.

Run installation and commands from `D:\software\atropos` unless a command
explicitly says otherwise. Use `.venv\Scripts\python.exe` for project commands.
The supported configuration directory is `config/`.

## Tests

Run the offline suite and syntax check from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m compileall -q src
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m ruff check src/backtest src/engine src/execution src/market_data src/recall src/ranker src/portfolio src/utils tests
.\.venv\Scripts\pre-commit.exe run --all-files
.\.venv\Scripts\python.exe -m backtest.run_recall --help
.\.venv\Scripts\python.exe -m backtest.run_rank --help
.\.venv\Scripts\python.exe -m backtest.run_portfolio --help
.\.venv\Scripts\python.exe -m backtest.recall_pipeline --help
.\.venv\Scripts\python.exe -m backtest.model_backtest --help
```

The same checks run in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml).
Formatting covers all Python files; lint covers maintained package code,
tests, and the model runner in the package. Historical research files remain
outside the lint scope because they contain machine-specific experiments and
are not part of the supported command surface.

The `tests/` directory contains tests suitable for automated runs. Historical
scripts under `archive/legacy_scripts/` are not the CI suite. Do not make them
part of automatic collection unless they are converted to isolated tests
without QMT, network, or machine-specific data dependencies.

Fixtures must be reproducible across processes and machines. Use fixed values,
stable seeds, and temporary files; do not derive test data from Python's
process-randomized `hash()` or from the wall clock.

## Naming and placement

Use lowercase `snake_case` for Python modules, packages, functions, and
variables. Use `CapWords` for classes and `UPPER_SNAKE_CASE` for constants.
Choose a descriptive module name and put it in the existing package that owns
its behavior. Recall strategy modules use the `recall_` prefix, ranking models
use `ranker_`, and automated test modules use `test_`.

| Code | File naming | Required interface |
|---|---|---|
| Recall route | `src/recall/recall_<route>.py` | `create_factor(params, name)` |
| Recall fusion | `src/recall_fusion/recall_fusion_f<number>_<description>.py` | One policy per module, one module per policy. Expose `fuse_day`. No Python scripts in `output/`, including temporary experiments. |
| Ranking model | `src/ranker/ranker_<model>.py` | `score(candidates)` |
| Portfolio logic | `src/portfolio/<responsibility>.py` | explicit allocation or state API |
| CLI adapter | `src/backtest/run.py` or `run_<stage>.py` | `main()` and package CLI |
| Shared simulation lifecycle | `src/engine/` | event ordering, strategy lifecycle, and simulation loop |
| Market and prediction input | `src/market_data/` | data schemas, adapters, and validation |
| Simulated trading | `src/execution/` | orders, fills, costs, and exchange rules |
| Performance output | `src/backtest/application/` | metrics, plots, and reports |
| Factor evaluation | `src/recall/metrics.py` | IC, RankIC, quantile returns, and factor decay |
| Backtest use case or command | `src/backtest/` | application service, CLI, and research orchestration |
| Run configuration | `config/<workflow>.json` | descriptive JSON; machine-local variants use ignored `*.local.json` |
| Generated data and reports | `output/<purpose>/` | never imported as source |

The stable `src/` packages are `backtest/`, `engine/`, `execution/`,
`market_data/`, `recall/`, `ranker/`, `portfolio/`, and `utils/`. `backtest/`
contains CLI/configuration, application assembly and research orchestration.
The engine, execution, and market-data packages remain separate because each
owns a distinct runtime responsibility. Backtest performance reports and
statistics live in `backtest/application/`. Cross-sectional factor metric
helpers live in `recall/metrics.py`, while factor-pipeline artifact assembly
lives in `backtest/recall_pipeline/metrics.py`.

Do not create directories or packages just to hold one helper, one temporary
experiment, or one command. Do not create catch-all names such as `core`,
`common`, `misc`, `scripts`, or a second package for an existing responsibility.
Create a directory only when it represents a stable responsibility that cannot
fit an existing directory. Before adding one, identify its owner and purpose,
then update the project map, architecture guide, package discovery, lint scope,
and CI in the same change.

Do not add standalone Python scripts wherever convenient. Put maintained
commands in the `backtest` package CLI and name the module for the command's
task. Put reusable behavior in the existing domain package that owns it:
recall routes in `src/recall/recall_<route>.py`, ranking models in
`src/ranker/ranker_<model>.py`, allocation and position behavior in
`src/portfolio/`, simulation behavior in `src/engine/`, order and fill behavior
in `src/execution/`, and input adapters in `src/market_data/`. Tests belong in
`tests/` and use `test_*.py` names. Retained one-off legacy diagnostics belong
under `archive/legacy_scripts/`. Do not add new root-level scripts or create a
`scripts/` directory for convenience.

Keep stage algorithms out of the event engine. Keep all project-local data
under Git-ignored `output/`. External input data may remain in its
producer-owned location and must be referenced through run configuration.
`config/` contains configuration only, and data files do not belong in source,
tests, archive, or documentation.

## Encoding and formatting

Store Python source, Markdown, JSON configuration, and other text files as
UTF-8 without a byte-order mark. Use LF line endings and end text files with a
newline. `.editorconfig` supplies the editor defaults. Use four spaces for
Python and TOML indentation and two spaces for JSON/YAML indentation.
Python formatting follows Ruff with a 100-character line length and a Python
3.9 syntax target. Keep CSV input encoding configurable because producer files
may use UTF-8 with or without a byte-order mark.

Factor-pipeline tests use temporary CSV fixtures and the local event engine.
They verify daily artifact schemas, stage manifest checksums, metric outputs,
and score-to-cash allocation invariants without scanning machine datasets.

因子研究修改还应覆盖：

- 阶段一、阶段二、阶段三的输入输出文件边界；
- 因子历史窗口在缺失交易日和新股上市日附近的行为；
- 自定义因子不能读取信号日之后的行情；
- 未来收益只进入阶段一指标，不进入阶段二和阶段三；
- 阶段二、阶段三对上游 `manifest.json` 和文件校验值的验证；
- 探索因子不会默认进入阶段二，正式因子的版本和评审记录必须完整；
- 股票目标仓位与现金仓位之和等于 1。

Backtest semantics need focused tests when changed:

- market-data validation and point-in-time availability;
- prediction timing and missing prediction behavior;
- order eligibility, fills, costs, lot sizes, and T+1 settlement;
- portfolio cash/position invariants and risk constraints;
- checkpoint compatibility and reproducibility metadata.

任何修改因子时间窗口、复权处理、点时数据访问、标签生成、研究阶段文件格式或研究回测
成交时点的变更，都要增加前视偏差或结果一致性回归测试，并在
`docs/ARCHITECTURE_CONSTRAINTS.md`、`docs/CHANGELOG.md` 和相关使用文档中记录。

## Adding a strategy

1. Implement event-driven adapters through `engine.strategy.Strategy`. Put candidate generation in `recall/`, ranking in `ranker/`, and target weights in `portfolio/`.
2. Keep market data and model outputs behind data-source interfaces; do not read ad-hoc CSVs in the engine loop.
3. Emit explicit signals or target intent and let portfolio/execution layers apply sizing and trading rules.
4. Add deterministic tests using temporary fixtures. Do not require local QMT, remote APIs, or files under `D:\tool\dataset`.
5. Add a config example only when the strategy has stable user-facing parameters; do not include private paths or local account information.

## Adding or changing a command

1. Prefer extending the package CLI or adding a package module; do not put new
   runnable code in the project root.
2. Load paths and run options through `BacktestConfig`. Relative paths in JSON
   are anchored to that JSON file.
3. Reuse `application.factory` for data, portfolio, broker, execution, risk,
   and model-strategy assembly.
4. Keep `--help` side-effect free. Keep validation separate from a full
   simulation and run `--validate-only` before expensive data scans.
5. If moving a command, search the whole project for Python imports, batch and
   PowerShell launchers, external scheduling-manager references, docs, and
   config references.

运行研究流程前，先阅读 [`USER_GUIDE.md`](USER_GUIDE.md) 和
[`RECALL_PIPELINE.md`](RECALL_PIPELINE.md)，确认数据格式、复权方式和
收盘后信号时间。测试不得把 `D:\tool\dataset` 或真实 PIT 数据目录作为输入。

## Simulation change checklist

For changes that can alter results, add a focused regression test and update
`docs/CHANGELOG.md`. The test should state which behavior is protected, such as
the eligible fill session, the price used, the prediction availability date,
or the settlement state. Avoid tests that merely repeat implementation details.

## Change hygiene

- Keep one responsibility per module and inject dependencies at the application boundary.
- Keep maintained runnable commands in the package CLI. Place retired one-off tools in `archive/legacy_scripts/`.
- Keep research data, model binaries, predictions, logs, and generated reports out of source changes.
- Never start model training from a normal backtest command.
- Document changes that alter simulation results in `docs/CHANGELOG.md`.
- Keep the README, agent guide, architecture constraints, configuration guide,
  and decision records synchronized when a boundary or supported command
  changes.
