# Agent and contributor contract

## Project-wide ownership

Before any development or review, apply [project boundaries](docs/PROJECT_BOUNDARIES.md)
to all modules, experiments, scripts, tests and automation. quant_etl owns PIT data,
samples and feature datasets. Hephaestus-Forge owns training, validation and model
export. Atropos owns inference, selection, simulation and evaluation. Check inputs,
outputs and producer ownership before implementing a change. Keep compatibility
with external prediction files. Never move training or raw ETL into Atropos.

Maintain all user-owned skills in AweKit and install them via its catalog. Do not commit skill copies here. Links below identify the initial migration. Use the installed AweKit versions for work.

Use the installed AweKit skill `recall-fusion-backtest-report` for **every** change to multi-route candidate fusion, including design, optimization, implementation, review and evaluation. Always use it for “融合回测报告” requests, even without a named method. This includes deduplication, truncation, capacity, quotas, consensus, learned fusion and unbounded pools. Apply its evaluation contract before choosing a method. For cross-stage work, keep separate recall, fusion and ranking reports. See [fusion experiments](docs/recall_fusion/EXPERIMENTS.md).

Use AweKit skill `atropos-ranker-research` for Stage 2 research, including look-ahead and overfitting checks.
For Stage 2 ranking reports use `ranker-backtest-report` (AweKit skill v1.3.0).
For Stage 1 candidate reports use [recall-backtest-report](https://github.com/52Pig/AweKit/blob/0ba0bfe0246febba9a641802b0c4a4d741e55947/skills/quant/recall-backtest-report/SKILL.md).
Keep their schemas, output paths and acceptance decisions separate.

Follow [Stage 2 artifact ownership](docs/ranker/DELIVERY.md). Use read-only producer manifests. Keep generated pools and standalone ranking runs under the Git-ignored Atropos `output/rank_pipeline/` tree.

## Read before changing code

1. [`README.md`](README.md) for the supported surface and project map.
2. [`docs/AGENT_GUIDE.md`](docs/AGENT_GUIDE.md) for the handoff workflow.
3. [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for boundaries and runtime flow.
4. [`docs/ARCHITECTURE_CONSTRAINTS.md`](docs/ARCHITECTURE_CONSTRAINTS.md) for non negotiable invariants.
5. [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) and [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) for tests and run configuration.

## Architecture rules

- `src/backtest/` owns CLI entry points, configuration, application assembly,
  reporting, and research orchestration. Reusable simulation lifecycle,
  execution, and market-data code stay in the top-level `src/engine/`,
  `src/execution/`, and `src/market_data/` packages. Stage-specific code
  belongs in `src/recall/`, `src/ranker/`, and `src/portfolio/`. Shared date
  and numerical helpers belong in `src/utils/`.
- Keep `src/backtest/run.py` as the CLI adapter and preserve
  `backtest.run.run_backtest` for package callers.
- Concrete runtime wiring belongs in `application.factory`. Do not repeat
  data source, portfolio, broker, fill, cost, and risk assembly in a new
  maintained runner.
- Add maintained runnable tools to the package CLI. Keep ad hoc historical
  experiments under `archive/legacy_scripts/` and do not add executables to the
  project root. Do not create standalone scripts or directories for
  convenience. Place new modules in the existing domain package that owns the
  behavior, and create a directory only for a stable responsibility that does
  not fit the current structure. Update the project map and CI when that
  exceptional case is necessary.
- Keep strategy code independent of CLI parsing, report file writing, and
  training jobs. Keep engine code independent of command line arguments and
  machine specific paths.
- Follow `docs/DEVELOPMENT.md` for directory ownership, file naming, encoding,
  and formatting conventions. Update the project map when a responsibility or
  supported module location changes.

## Data and operations rules

- Keep producer-owned market data, predictions, and models at their external
  data roots and reference them explicitly from run configurations. Any local
  data snapshot, cache, log, checkpoint, or generated report belongs under the
  Git-ignored `output/` directory. Do not create a project-root `data/`
  directory or put data files under `src/`, `tests/`, `archive/`, or other
  source/documentation directories. `config/` may contain only configuration
  files. Common dataset formats are ignored by Git, while tracked source code,
  documentation, and configuration remain in their domain directories.
- Do not move, overwrite, or commit local market data, predictions, trained
  models, logs, checkpoints, or generated reports in a code only change.
- Do not add training execution to a backtest command. Atropos consumes model
  artifacts and prediction files produced by Hephaestus-Forge.
- Before moving a historical script, check `.bat`, `.ps1`, external scheduler,
  and Python import references. Retained one-off diagnostics belong under
  `archive/legacy_scripts/`.

## Verification rules

- Keep automated tests offline and deterministic. Use temporary fixtures; do
  not call QMT, broker accounts, remote data services, or paths under
  `D:\tool\dataset` from tests.
- Run `.venv\Scripts\python.exe -m pytest -q`,
  `.venv\Scripts\python.exe -m compileall -q src`,
  `.venv\Scripts\python.exe -m ruff format --check .`,
  and `.venv\Scripts\python.exe -m ruff check src/backtest src/engine src/execution src/market_data src/recall src/ranker src/portfolio src/utils tests`
  after Python changes. For CLI changes, also run the affected `--help` check;
  run `--validate-only` only when its configured local data paths are safe to
  scan.
- CI runs from `.github/workflows/ci.yml`. Formatting covers the full Python
  tree. Lint covers maintained package code, tests, and the supported model
  runner; retained research experiments are outside that maintained check
  scope.
- Any change to order or fill semantics, prediction timing, corporate actions,
  costs, settlement, or missing data policy requires focused regression tests
  and an entry in `docs/CHANGELOG.md`.

## Handoff requirement

Before handing work to another agent, record the changed files, commands run,
test results, remaining risks, and any external data or service prerequisite.
Use the checklist in `docs/AGENT_GUIDE.md`; do not leave unexplained temporary
files or generated artifacts in the source tree.
